use ring::digest::{Context, SHA256, digest};
use serde::Serialize;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use tokio_util::bytes::Bytes;

use super::ids::uuid_v4;

const PAGE: usize = 64 * 1024;

pub type MapPages = fn(&File) -> io::Result<Box<dyn AsRef<[u8]> + Send + Sync>>;

struct Page {
    len: u32,
    hash: [u8; 32],
}

impl Page {
    fn new(bytes: &[u8]) -> Self {
        Self { len: bytes.len() as u32, hash: digest(&SHA256, bytes).as_ref().try_into().expect("SHA-256 length") }
    }

    fn verify(&self, bytes: &[u8]) -> io::Result<()> {
        if bytes.len() != self.len as usize || digest(&SHA256, bytes).as_ref() != self.hash {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "history page checksum mismatch"));
        }
        Ok(())
    }
}

struct Mapping(Box<dyn AsRef<[u8]> + Send + Sync>);

impl AsRef<[u8]> for Mapping {
    fn as_ref(&self) -> &[u8] {
        self.0.as_ref().as_ref()
    }
}

struct Sealed {
    mapped: Bytes,
    pages: Box<[Page]>,
}

struct DigestWriter<'a> {
    target: &'a mut BufWriter<File>,
    pages: &'a mut Vec<Page>,
    hash: Context,
    partial: usize,
    written: usize,
}

impl DigestWriter<'_> {
    fn finish_page(&mut self) {
        if self.partial != 0 {
            let hash = std::mem::replace(&mut self.hash, Context::new(&SHA256)).finish();
            self.pages.push(Page { len: self.partial as u32, hash: hash.as_ref().try_into().expect("SHA-256 length") });
            self.partial = 0;
        }
    }
}

impl Write for DigestWriter<'_> {
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        if input.len() > isize::MAX as usize - self.written {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "history snapshot exceeds the addressable range"));
        }
        let written = self.target.write(input)?;
        let mut bytes = &input[..written];
        while !bytes.is_empty() {
            let (part, rest) = bytes.split_at(bytes.len().min(PAGE - self.partial));
            self.hash.update(part);
            self.partial += part.len();
            if self.partial == PAGE {
                self.finish_page();
            }
            bytes = rest;
        }
        self.written += written;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.target.flush()
    }
}

pub(super) struct Pages {
    writer: Option<BufWriter<File>>,
    reader: File,
    end: usize,
    pages: Vec<Page>,
    lease: Arc<OnceLock<Sealed>>,
}

impl Pages {
    pub(super) fn serialize(value: &(impl Serialize + ?Sized), map: MapPages) -> io::Result<Range> {
        let mut pages = Self::new()?;
        let mut writer = DigestWriter {
            target: pages.writer.as_mut().expect("new pages"),
            pages: &mut pages.pages,
            hash: Context::new(&SHA256),
            partial: 0,
            written: 0,
        };
        serde_json::to_writer(&mut writer, value)?;
        writer.finish_page();
        pages.end = writer.written;
        let range = Range { lease: pages.lease.clone(), offset: 0, len: pages.end, first: 0 };
        pages.seal(map)?;
        Ok(range)
    }

    pub(super) fn new() -> io::Result<Self> {
        Self::in_directory(&std::env::temp_dir())
    }

    fn in_directory(directory: &Path) -> io::Result<Self> {
        let path = directory.join(format!("pi-history-{}", uuid_v4()));
        let mut options = OpenOptions::new();
        options.create_new(true).write(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o400);
        let writer = options.open(&path)?;
        let reader = File::open(&path);
        fs::remove_file(&path)?;
        let reader = reader?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let expected = writer.metadata()?;
            let actual = reader.metadata()?;
            if (expected.dev(), expected.ino()) != (actual.dev(), actual.ino()) || actual.nlink() != 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "history snapshot file changed"));
            }
        }
        Ok(Self {
            writer: Some(BufWriter::with_capacity(PAGE, writer)),
            reader,
            end: 0,
            pages: Vec::new(),
            lease: Arc::default(),
        })
    }

    pub(super) fn push(&mut self, bytes: &[u8]) -> io::Result<Range> {
        let end = self.end.checked_add(bytes.len()).filter(|end| *end <= isize::MAX as usize).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "history snapshot exceeds the addressable range")
        })?;
        let writer = self.writer.as_mut().ok_or_else(write_failed)?;
        if let Err(error) = writer.write_all(bytes) {
            self.writer = None;
            return Err(error);
        }
        let range = Range { lease: self.lease.clone(), offset: self.end, len: bytes.len(), first: self.pages.len() };
        self.pages.extend(bytes.chunks(PAGE).map(Page::new));
        self.end = end;
        Ok(range)
    }

    pub(super) fn seal(self, map: MapPages) -> io::Result<()> {
        let mut writer = self.writer.ok_or_else(write_failed)?;
        writer.flush()?;
        drop(writer);
        if self.reader.metadata()?.len() != self.end as u64 {
            return Err(incomplete());
        }
        let mapped = Bytes::from_owner(Mapping(map(&self.reader)?));
        let mut bytes = mapped.as_ref();
        if bytes.len() != self.end {
            return Err(incomplete());
        }
        for page in &self.pages {
            let (part, rest) = bytes.split_at_checked(page.len as usize).ok_or_else(incomplete)?;
            page.verify(part)?;
            bytes = rest;
        }
        let sealed = Sealed { mapped, pages: self.pages.into_boxed_slice() };
        self.lease.set(sealed).map_err(|_| io::Error::other("history snapshot already sealed"))
    }
}

fn write_failed() -> io::Error {
    io::Error::other("history snapshot write previously failed")
}

fn incomplete() -> io::Error {
    io::Error::new(io::ErrorKind::UnexpectedEof, "history snapshot length mismatch")
}

#[derive(Clone)]
pub(super) struct Range {
    lease: Arc<OnceLock<Sealed>>,
    offset: usize,
    len: usize,
    first: usize,
}

impl fmt::Debug for Range {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        output.debug_struct("Range").field("offset", &self.offset).field("len", &self.len).finish_non_exhaustive()
    }
}

impl Range {
    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn bytes(&self) -> io::Result<&[u8]> {
        let sealed = self.lease.get().ok_or_else(|| io::Error::other("history snapshot is unsealed"))?;
        let bytes = sealed.mapped.get(self.offset..self.offset + self.len).ok_or_else(incomplete)?;
        for (index, part) in bytes.chunks(PAGE).enumerate() {
            sealed.pages[self.first + index].verify(part)?;
        }
        Ok(bytes)
    }

    pub(super) fn share(&self, range: std::ops::Range<usize>) -> io::Result<Bytes> {
        let part = self.bytes()?.get(range).ok_or_else(incomplete)?;
        let sealed = self.lease.get().expect("verified pages are sealed");
        Ok(sealed.mapped.slice_ref(part))
    }

    pub(super) fn write_to(&self, writer: &mut impl Write) -> io::Result<()> {
        for page in self.bytes()?.chunks(PAGE) {
            writer.write_all(page)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
