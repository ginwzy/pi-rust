use base64::{Engine as _, engine::general_purpose::STANDARD};
use tokio_util::bytes::Bytes;

use super::ImageData;

#[test]
fn original_bytes_must_match_every_decoded_block() {
    let original = Bytes::from(vec![0x83; 24 * 1024 + 2]);
    let encoded = STANDARD.encode(&original);
    let shared = ImageData::from_encoded_and_original(encoded.clone().into(), original.clone()).unwrap();
    assert_eq!(shared.original_bytes().unwrap().as_ptr(), original.as_ptr());
    assert_eq!(serde_json::to_string(&shared).unwrap(), serde_json::to_string(&encoded).unwrap());
    let mut different = original.to_vec();
    *different.last_mut().unwrap() ^= 1;
    assert!(ImageData::from_encoded_and_original(encoded.clone().into(), different.into()).is_none());
    assert!(ImageData::from_encoded_and_original(encoded.trim_end_matches('=').to_owned().into(), original).is_none());
}
