use super::*;
use std::io::Read;
use std::os::unix::fs::{FileExt, MetadataExt};

fn reject(_: &UploadFile) -> io::Result<Box<dyn AsRef<[u8]> + Send + Sync>> {
    Err(io::Error::other("mapper rejected request"))
}

#[test]
fn optional_mapping_starts_only_above_the_limit() {
    let cancel = CancellationToken::new();
    let payload = vec![b'a'; IN_MEMORY + 1];
    let mut small = Encoder::new(Some(reject), &cancel);
    small.write_all(&payload[..IN_MEMORY]).unwrap();
    assert_eq!(small.finish().unwrap().as_ref(), &payload[..IN_MEMORY]);

    let mut standalone = Encoder::new(None, &cancel);
    standalone.write_all(&payload).unwrap();
    assert!(standalone.file.is_none());
    assert_eq!(standalone.finish().unwrap().as_ref(), &payload);

    let mut mapped = Encoder::new(Some(reject), &cancel);
    mapped.write_all(&payload).unwrap();
    assert!(mapped.memory.capacity() == 0 && mapped.file.is_some());
    assert_eq!(mapped.finish().unwrap_err().to_string(), "mapper rejected request");
}

#[test]
fn large_segments_replay_exactly_from_an_unlinked_read_only_file() {
    let payload = (0..IN_MEMORY + BLOCK + 1).map(|index| index as u8).collect::<Vec<_>>();
    let cancel = CancellationToken::new();
    let mut encoder = Encoder::new(
        Some(|sealed| {
            let mut reader = sealed.as_ref();
            let metadata = reader.metadata()?;
            assert_eq!(metadata.nlink(), 0);
            assert_eq!(metadata.mode() & 0o777, 0o400);
            assert!(reader.write_at(b"change", 0).is_err());
            let mut bytes = Vec::new();
            reader.read_to_end(&mut bytes)?;
            Ok(Box::new(bytes))
        }),
        &cancel,
    );
    encoder.write_all(&payload[..7]).unwrap();
    encoder.write_all(&payload[7..]).unwrap();
    assert_eq!(encoder.finish().unwrap().as_ref(), &payload);

    let mut truncated = Encoder::new(Some(|_| Ok(Box::new(vec![b'x']))), &cancel);
    truncated.write_all(&payload).unwrap();
    assert_eq!(truncated.finish().unwrap_err().kind(), io::ErrorKind::InvalidData);
}

#[test]
fn cancelled_spill_drops_without_mapping_or_publishing_partial_bytes() {
    let cancel = CancellationToken::new();
    let mut encoder = Encoder::new(Some(|_| panic!("cancelled upload was mapped")), &cancel);
    encoder.write_all(&vec![b'x'; IN_MEMORY + 1]).unwrap();
    assert_eq!(encoder.file.as_ref().unwrap().reader.metadata().unwrap().nlink(), 0);
    cancel.cancel();
    assert!(encoder.write_all(b"tail").is_err());
    assert!(encoder.finish().is_err());
}

#[test]
fn missing_temp_directory_fails_on_the_first_spilled_write() {
    const CHILD: &str = "PI_TEST_UPLOAD_WITH_MISSING_TMPDIR";
    if std::env::var_os(CHILD).is_some() {
        let cancel = CancellationToken::new();
        let mut encoder = Encoder::new(Some(reject), &cancel);
        let failure = encoder.write_all(&vec![b'x'; IN_MEMORY + 1]).unwrap_err();
        assert_eq!(failure.kind(), io::ErrorKind::NotFound);
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let name = concat!(module_path!(), "::missing_temp_directory_fails_on_the_first_spilled_write");
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name.split_once("::").unwrap().1])
        .env("TMPDIR", root.path().join("missing"))
        .env(CHILD, "1")
        .output()
        .unwrap();
    let output = String::from_utf8_lossy(&child.stdout);
    assert!(child.status.success() && output.contains("1 passed"), "{output}");
}
