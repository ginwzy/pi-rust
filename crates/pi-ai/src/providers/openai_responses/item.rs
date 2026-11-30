use std::fmt::{self, Display};

use serde::ser::SerializeSeq;
use serde::{Serialize, Serializer};
use serde_json::Value;

use crate::types::{ContentBlock, UserContent};

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum Item<'a> {
    Json(Value),
    User {
        role: &'static str,
        content: Parts<'a>,
    },
    Tool {
        #[serde(rename = "type")]
        kind: &'static str,
        call_id: &'a str,
        output: Output<'a>,
    },
}

impl<'a> Item<'a> {
    pub(super) fn user(content: &'a UserContent) -> Option<Self> {
        if let UserContent::Blocks(blocks) = content
            && !blocks.iter().any(|block| part(block).is_some())
        {
            return None;
        }
        Some(Self::User { role: "user", content: Parts(content) })
    }

    pub(super) fn tool(
        kind: &'static str,
        call_id: &'a str,
        blocks: &'a [ContentBlock],
        supports_images: bool,
    ) -> Self {
        Self::Tool { kind, call_id, output: Output { blocks, supports_images } }
    }

    pub(super) fn into_value(self) -> Result<Value, String> {
        match self {
            Self::Json(value) => Ok(value),
            structured => serde_json::to_value(structured).map_err(|error| error.to_string()),
        }
    }
}

pub(super) struct Parts<'a>(&'a UserContent);

impl Serialize for Parts<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            UserContent::Text(text) => [Part::Text { text: Text::One(text) }].serialize(serializer),
            UserContent::Blocks(blocks) => serializer.collect_seq(blocks.iter().filter_map(part)),
        }
    }
}

pub(super) struct Output<'a> {
    blocks: &'a [ContentBlock],
    supports_images: bool,
}

impl Serialize for Output<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let has_text = self.blocks.iter().filter_map(ContentBlock::as_text).any(|text| !text.trim().is_empty());
        let images = self.blocks.iter().any(|block| matches!(block, ContentBlock::Image { .. }));
        if !images || !self.supports_images {
            return if has_text {
                serializer.collect_str(&Joined(self.blocks))
            } else {
                serializer.serialize_str(if images { "(see attached image)" } else { "(no tool output)" })
            };
        }
        let mut sequence = serializer.serialize_seq(None)?;
        if has_text {
            sequence.serialize_element(&Part::Text { text: Text::Joined(Joined(self.blocks)) })?;
        }
        for image in self.blocks.iter().filter(|block| block.as_text().is_none()).filter_map(part) {
            sequence.serialize_element(&image)?;
        }
        sequence.end()
    }
}

#[derive(Serialize)]
#[serde(tag = "type")]
enum Part<'a> {
    #[serde(rename = "input_text")]
    Text { text: Text<'a> },
    #[serde(rename = "input_image")]
    Image { detail: &'static str, image_url: DataUrl<'a> },
}

fn part(block: &ContentBlock) -> Option<Part<'_>> {
    match block {
        ContentBlock::Text { text, .. } => Some(Part::Text { text: Text::One(text) }),
        ContentBlock::Image { data, mime_type } => {
            Some(Part::Image { detail: "auto", image_url: DataUrl(mime_type, data) })
        }
        _ => None,
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum Text<'a> {
    One(&'a str),
    Joined(Joined<'a>),
}

struct Joined<'a>(&'a [ContentBlock]);

impl Display for Joined<'_> {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, text) in self.0.iter().filter_map(ContentBlock::as_text).enumerate() {
            if index != 0 {
                output.write_str("\n")?;
            }
            output.write_str(text)?;
        }
        Ok(())
    }
}

impl Serialize for Joined<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

struct DataUrl<'a>(&'a str, &'a str);

impl Display for DataUrl<'_> {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(output, "data:{};base64,", self.0)?;
        let mut remaining = self.1;
        while !remaining.is_empty() {
            let mut end = remaining.len().min(64 * 1024);
            while !remaining.is_char_boundary(end) {
                end -= 1;
            }
            let (part, rest) = remaining.split_at(end);
            output.write_str(part)?;
            remaining = rest;
        }
        Ok(())
    }
}

impl Serialize for DataUrl<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn borrowed_values_escape_strings_and_preserve_tool_output_order() {
        let data = format!("{}中文\"\n", "A".repeat(64 * 1024 - 1));
        let mime = "image/x-\"\t";
        let url = format!("data:{mime};base64,{data}");
        let image = ContentBlock::Image { mime_type: mime.into(), data: data.into() };
        let blocks = vec![ContentBlock::text(" \n"), image, ContentBlock::text("中\"文")];
        let part = json!({"type":"input_image","detail":"auto","image_url":url});
        let text = json!({"type":"input_text","text":" \n\n中\"文"});
        let item = Item::tool("function_call_output", "id", &blocks, true);
        let tool = json!({"type":"function_call_output","call_id":"id","output":[text,part]});
        assert_eq!(serde_json::to_vec(&item).unwrap(), serde_json::to_vec(&tool).unwrap());
        assert_eq!(item.into_value().unwrap(), tool);
        assert_eq!(
            Item::tool("custom_tool_call_output", "id", &blocks, false).into_value().unwrap()["output"],
            " \n\n中\"文"
        );
        assert_eq!(
            Item::tool("function_call_output", "id", &blocks[..2], false).into_value().unwrap()["output"],
            "(see attached image)"
        );
        assert_eq!(
            Item::tool("function_call_output", "id", &blocks[..1], false).into_value().unwrap()["output"],
            "(no tool output)"
        );
        let content = UserContent::Blocks(blocks);
        let item = Item::user(&content).unwrap();
        let user = json!({"role":"user","content":[{"type":"input_text","text":" \n"},part,{"type":"input_text","text":"中\"文"}]});
        assert_eq!(serde_json::to_vec(&item).unwrap(), serde_json::to_vec(&user).unwrap());
        assert_eq!(item.into_value().unwrap(), user);
    }
}
