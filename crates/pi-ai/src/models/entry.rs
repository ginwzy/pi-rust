use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, LazyLock, OnceLock};

use serde::Deserialize;
use serde_json::value::RawValue;

use crate::Model;

#[derive(Deserialize)]
struct Index<'a> {
    #[serde(borrow)]
    provider: Cow<'a, str>,
    #[serde(borrow)]
    id: Cow<'a, str>,
    #[serde(borrow)]
    name: Cow<'a, str>,
    #[serde(rename = "type", borrow)]
    kind: Option<Cow<'a, str>>,
}

struct Bundled {
    index: Index<'static>,
    json: &'static RawValue,
    decoded: OnceLock<Arc<Model>>,
}

impl Bundled {
    fn index(json: &'static RawValue) -> Self {
        Self {
            index: serde_json::from_str(json.get()).expect("valid bundled model identity"),
            json,
            decoded: OnceLock::new(),
        }
    }

    fn arc(&self) -> &Arc<Model> {
        self.decoded.get_or_init(|| Arc::new(serde_json::from_str(self.json.get()).expect("valid bundled model")))
    }
}

static BUNDLED: LazyLock<Box<[Bundled]>> = LazyLock::new(|| {
    [include_str!("../../models.json"), include_str!("../../models.extra.json")]
        .into_iter()
        .flat_map(|text| serde_json::from_str::<Vec<&RawValue>>(text).expect("valid bundled catalog"))
        .map(Bundled::index)
        .collect()
});

#[derive(Clone)]
enum Source {
    Bundled(&'static Bundled),
    Owned(Arc<Model>),
}

/// A shared catalog entry. Bundled identities and names can be read before decoding the model.
#[derive(Clone)]
pub struct CatalogEntry(Source);

impl fmt::Debug for CatalogEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.key().fmt(formatter)
    }
}

impl From<Arc<Model>> for CatalogEntry {
    fn from(model: Arc<Model>) -> Self {
        Self(Source::Owned(model))
    }
}

impl CatalogEntry {
    pub fn provider(&self) -> &str {
        match &self.0 {
            Source::Bundled(record) => &record.index.provider,
            Source::Owned(model) => &model.provider,
        }
    }

    pub fn id(&self) -> &str {
        match &self.0 {
            Source::Bundled(record) => &record.index.id,
            Source::Owned(model) => &model.id,
        }
    }

    pub(super) fn name(&self) -> &str {
        match &self.0 {
            Source::Bundled(record) => &record.index.name,
            Source::Owned(model) => &model.name,
        }
    }

    pub fn model_type(&self) -> Option<&str> {
        match &self.0 {
            Source::Bundled(record) => record.index.kind.as_deref(),
            Source::Owned(model) => model.model_type.as_deref(),
        }
    }

    pub fn kind(&self) -> &str {
        self.model_type().unwrap_or("chat")
    }

    pub(super) fn key(&self) -> (&str, &str, &str) {
        (self.provider(), self.id(), self.kind())
    }

    pub fn arc(&self) -> &Arc<Model> {
        match &self.0 {
            Source::Bundled(record) => record.arc(),
            Source::Owned(model) => model,
        }
    }

    pub(super) fn make_mut(&mut self) -> &mut Model {
        if let Source::Bundled(record) = &self.0 {
            self.0 = Source::Owned(record.arc().clone());
        }
        let Source::Owned(model) = &mut self.0 else { unreachable!() };
        Arc::make_mut(model)
    }
}

/// All built-in entries in their original catalog order.
pub fn builtin_model_entries() -> impl ExactSizeIterator<Item = CatalogEntry> + Clone {
    BUNDLED.iter().map(|record| CatalogEntry(Source::Bundled(record)))
}

/// Models shipped with this crate.
pub fn builtin_model_arcs() -> &'static [Arc<Model>] {
    static ALL: LazyLock<Vec<Arc<Model>>> =
        LazyLock::new(|| BUNDLED.iter().map(|record| record.arc().clone()).collect());
    &ALL
}

/// Models shipped with this crate, without the owning handles.
pub fn builtin_models() -> impl ExactSizeIterator<Item = &'static Model> + Clone {
    BUNDLED.iter().map(|record| record.arc().as_ref())
}

#[cfg(test)]
mod tests;
