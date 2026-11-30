use super::*;
use crate::models::ModelRegistry;

#[test]
fn provider_and_identity_queries_decode_only_matching_model_bodies() {
    static RECORDS: LazyLock<[Bundled; 4]> = LazyLock::new(|| {
        [
            r#"{"provider":"first","id":"one","name":"Number one","api":"chat","baseUrl":"one"}"#,
            r#"{"provider":"first","id":"two","name":"Second","api":"chat","baseUrl":"two"}"#,
            r#"{"provider":"last","id":"end","name":"Quoted \"name\"","api":"chat","baseUrl":"end"}"#,
            r#"{"provider":"first","id":"one","name":"Judge","type":"classifier","api":"score","baseUrl":"one"}"#,
        ]
        .map(|json| Bundled::index(serde_json::from_str(json).unwrap()))
    });
    let registry =
        ModelRegistry::from_entries(RECORDS.iter().map(|record| CatalogEntry(Source::Bundled(record))).collect());
    let loaded = || RECORDS.each_ref().map(|record| record.decoded.get().is_some());
    let mut session = registry.clone();
    assert_eq!(session.providers(), ["first", "last"]);
    assert_eq!(session.all_models().len(), 4);
    assert!(session.has_provider("last"));
    assert!(session.find("last", "missing").is_none());
    session.apply_json(r#"{"providers":{"first":{"apiKey":"test"}}}"#).unwrap();
    session.set_configured_providers(["last".into()].into());
    assert_eq!(loaded(), [false; 4]);
    assert_eq!(session.available_models()[0].id, "end");
    assert_eq!(session.resolve("QUOTED", None).unwrap().name, "Quoted \"name\"");
    assert_eq!(loaded(), [false, false, true, false]);
    session.apply_json(r#"{"providers":{"first":{"modelOverrides":{"two":{"name":"Only here"}}}}}"#).unwrap();
    assert_eq!(session.find("first", "two").unwrap().name, "Only here");
    assert_eq!(registry.find("first", "two").unwrap().name, "Second");
    session.retain_providers(|provider| provider == "first");
    assert_eq!(loaded(), [false, true, true, false]);
    let handles = session.all_model_arcs();
    assert_eq!(handles.len(), 3);
    assert_eq!(loaded(), [true; 4]);
    assert!(Arc::ptr_eq(&handles[0], &registry.all_model_arcs()[0]));
    assert!(!Arc::ptr_eq(&handles[1], &registry.all_model_arcs()[1]));
    assert!(Arc::ptr_eq(&handles[2], &registry.all_model_arcs()[3]));
}

#[test]
fn bundled_index_preserves_every_definition_order_and_handle() {
    let expected: Vec<Model> = [include_str!("../../../models.json"), include_str!("../../../models.extra.json")]
        .into_iter()
        .flat_map(|text| serde_json::from_str::<Vec<Model>>(text).unwrap())
        .collect();
    let registry = ModelRegistry::builtin();
    let entries = registry.entries();
    assert_eq!(entries.len(), expected.len());
    for ((entry, handle), expected) in entries.iter().zip(builtin_model_arcs()).zip(&expected) {
        assert_eq!(
            entry.key(),
            (expected.provider.as_str(), expected.id.as_str(), expected.model_type.as_deref().unwrap_or("chat"))
        );
        assert_eq!(entry.name(), expected.name);
        assert_eq!(entry.arc().as_ref(), expected);
        assert!(Arc::ptr_eq(entry.arc(), handle));
    }
}
