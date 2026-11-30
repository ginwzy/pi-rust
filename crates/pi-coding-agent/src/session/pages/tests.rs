mod custom;

use super::*;
use std::fs::File;
use std::io::{self, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn contents(mut file: &File) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn readonly_map(mut file: &File) -> io::Result<Box<dyn AsRef<[u8]> + Send + Sync>> {
    assert!(file.write_all(b"x").is_err());
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let metadata = file.metadata()?;
        assert_eq!(metadata.mode() & 0o777, 0o400);
        assert_eq!(metadata.nlink(), 0);
    }
    Ok(Box::new(contents(file)?))
}

#[test]
fn anonymous_ranges_share_a_sealed_generation_until_the_last_reader_drops() {
    let directory = tempfile::tempdir().unwrap();
    let payload = (0..PAGE * 2 + 17).map(|index| (index % 251) as u8).collect::<Vec<_>>();
    let mut pages = Pages::in_directory(directory.path()).unwrap();
    let first = pages.push(b"prefix").unwrap();
    let empty = pages.push(b"").unwrap();
    let large = pages.push(&payload).unwrap();
    let tail = pages.push(b"tail").unwrap();
    let lifetime = Arc::downgrade(&large.lease);
    assert_eq!(large.len(), payload.len());
    assert!(first.bytes().is_err());
    assert!(empty.bytes().is_err());
    #[cfg(unix)]
    assert_eq!(directory.path().read_dir().unwrap().count(), 0);
    pages.seal(readonly_map).unwrap();
    assert_eq!(directory.path().read_dir().unwrap().count(), 0);
    assert_eq!(first.bytes().unwrap(), b"prefix");
    assert!(empty.bytes().unwrap().is_empty());
    assert_eq!(tail.bytes().unwrap(), b"tail");
    let other = large.clone();
    std::thread::scope(|scope| {
        let read = scope.spawn(|| other.bytes().unwrap());
        let bytes = large.bytes().unwrap();
        assert_eq!(bytes, payload);
        assert!(std::ptr::eq(bytes, read.join().unwrap()));
    });
    drop((first, empty, tail, large));
    assert!(lifetime.upgrade().is_some());
    let mut writes = ChunkSizes::default();
    other.write_to(&mut writes).unwrap();
    assert_eq!(writes.0, [PAGE, PAGE, 17]);
    drop(other);
    assert!(lifetime.upgrade().is_none());
}

#[derive(Default)]
struct ChunkSizes(Vec<usize>);

impl Write for ChunkSizes {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.push(bytes.len());
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn invalid_maps_publish_no_ranges() {
    let tail_changed: MapPages = |file| {
        let mut bytes = contents(file)?;
        *bytes.last_mut().unwrap() ^= 1;
        Ok(Box::new(bytes))
    };
    let short: MapPages = |file| {
        let mut bytes = contents(file)?;
        bytes.pop();
        Ok(Box::new(bytes))
    };
    let failed: MapPages = |_| Err(io::ErrorKind::PermissionDenied.into());
    for (map, expected) in [
        (tail_changed, io::ErrorKind::InvalidData),
        (short, io::ErrorKind::UnexpectedEof),
        (failed, io::ErrorKind::PermissionDenied),
    ] {
        let mut pages = Pages::new().unwrap();
        let first = pages.push(b"first").unwrap();
        let last = pages.push(&vec![123; PAGE + 32]).unwrap();
        assert_eq!(pages.seal(map).unwrap_err().kind(), expected);
        assert!(first.bytes().is_err());
        let mut output = Vec::new();
        assert!(last.write_to(&mut output).is_err());
        assert!(output.is_empty());
    }
}

#[test]
fn truncated_backing_file_is_rejected_before_mapping() {
    let mut pages = Pages::new().unwrap();
    let range = pages.push(b"saved").unwrap();
    let writer = pages.writer.as_mut().unwrap();
    writer.flush().unwrap();
    writer.get_ref().set_len(2).unwrap();
    assert_eq!(
        pages.seal(|_| panic!("truncated file reached the mapper")).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert!(range.bytes().is_err());
}

#[test]
fn a_failed_append_rejects_the_generation() {
    let mut pages = Pages::new().unwrap();
    let first = pages.push(b"saved").unwrap();
    pages.writer = Some(std::io::BufWriter::with_capacity(PAGE, pages.reader.try_clone().unwrap()));
    assert!(pages.push(&vec![1; PAGE + 1]).is_err());
    assert!(pages.push(b"another").is_err());
    assert!(pages.seal(|_| panic!("write failure reached the mapper")).is_err());
    assert!(first.bytes().is_err());
}

#[test]
fn read_checks_every_page_before_writing_a_range() {
    let mut pages = Pages::new().unwrap();
    let mut range = pages.push(&vec![26; PAGE * 2]).unwrap();
    pages.seal(readonly_map).unwrap();
    let sealed = Arc::get_mut(&mut range.lease).unwrap().get_mut().unwrap();
    let mut damaged = sealed.mapped.to_vec();
    damaged[PAGE] ^= 1;
    sealed.mapped = damaged.into();
    let mut output = Vec::new();
    assert_eq!(range.bytes().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert_eq!(range.share(0..1).unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert_eq!(range.write_to(&mut output).unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(output.is_empty());
    let sealed = Arc::get_mut(&mut range.lease).unwrap().get_mut().unwrap();
    sealed.mapped.truncate(PAGE);
    assert_eq!(range.bytes().unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
}

#[test]
fn only_the_validated_mapping_is_exposed() {
    struct Alternating(AtomicBool);

    impl AsRef<[u8]> for Alternating {
        fn as_ref(&self) -> &[u8] {
            if self.0.swap(true, Ordering::Relaxed) { b"other" } else { b"saved" }
        }
    }

    let mut pages = Pages::new().unwrap();
    let range = pages.push(b"saved").unwrap();
    pages.seal(|_| Ok(Box::new(Alternating(AtomicBool::new(false))))).unwrap();
    assert_eq!(range.bytes().unwrap(), b"saved");
    assert_eq!(range.clone().bytes().unwrap(), b"saved");
}

#[test]
fn abandoned_writers_never_publish_and_empty_generations_can_seal() {
    let mut pages = Pages::new().unwrap();
    let abandoned = pages.push(b"pending").unwrap();
    drop(pages);
    assert!(abandoned.bytes().is_err());
    let mut pages = Pages::new().unwrap();
    let empty = pages.push(b"").unwrap();
    pages.seal(readonly_map).unwrap();
    assert!(empty.bytes().unwrap().is_empty());
}
