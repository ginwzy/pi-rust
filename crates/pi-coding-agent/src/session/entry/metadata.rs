#[derive(Clone, Debug)]
pub(super) struct Metadata {
    text: Box<str>,
    kind_end: usize,
    id_end: usize,
    parent_end: Option<usize>,
}

impl Metadata {
    pub(super) fn new(kind: &str, id: &str, parent: Option<&str>, timestamp: &str) -> Self {
        let mut text = String::with_capacity(kind.len() + id.len() + parent.map_or(0, str::len) + timestamp.len());
        text.push_str(kind);
        let kind_end = text.len();
        text.push_str(id);
        let id_end = text.len();
        let parent_end = parent.map(|parent| {
            text.push_str(parent);
            text.len()
        });
        text.push_str(timestamp);
        Self { text: text.into_boxed_str(), kind_end, id_end, parent_end }
    }

    pub(super) fn kind(&self) -> &str {
        &self.text[..self.kind_end]
    }

    pub(super) fn id(&self) -> &str {
        &self.text[self.kind_end..self.id_end]
    }

    pub(super) fn parent(&self) -> Option<&str> {
        self.parent_end.map(|end| &self.text[self.id_end..end])
    }

    pub(super) fn timestamp(&self) -> &str {
        &self.text[self.parent_end.unwrap_or(self.id_end)..]
    }
}
