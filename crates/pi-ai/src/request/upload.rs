pub(crate) mod stream;

use std::fs::File;
use std::io::{self, Write};

use tokio_util::bytes::Bytes;
use tokio_util::sync::CancellationToken;

/// Maps the complete immutable request. The returned bytes own their lifetime independently of the descriptor.
pub type MapUpload = fn(&UploadFile) -> io::Result<Box<dyn AsRef<[u8]> + Send + Sync>>;

/// A private, unlinked request file whose sole writer has been closed by the SDK.
pub struct UploadFile(File);

impl AsRef<File> for UploadFile {
    fn as_ref(&self) -> &File {
        &self.0
    }
}

pub(crate) const BLOCK: usize = 64 * 1024;
const IN_MEMORY: usize = 256 * 1024;

pub(crate) struct Encoder<'a> {
    memory: Vec<u8>,
    #[cfg(unix)]
    map: Option<MapUpload>,
    #[cfg(unix)]
    file: Option<PrivateFile>,
    cancel: &'a CancellationToken,
}

impl<'a> Encoder<'a> {
    pub(crate) fn new(map: Option<MapUpload>, cancel: &'a CancellationToken) -> Self {
        #[cfg(not(unix))]
        let _ = map;
        Self {
            memory: Vec::new(),
            #[cfg(unix)]
            map,
            #[cfg(unix)]
            file: None,
            cancel,
        }
    }

    pub(crate) fn finish(self) -> io::Result<Bytes> {
        self.check_cancelled()?;
        #[cfg(unix)]
        if let Some(file) = self.file {
            return file.seal();
        }
        Ok(Bytes::from(self.memory))
    }

    fn check_cancelled(&self) -> io::Result<()> {
        if self.cancel.is_cancelled() { Err(io::Error::other("Request was aborted")) } else { Ok(()) }
    }
}

impl Write for Encoder<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        for part in bytes.chunks(BLOCK) {
            self.check_cancelled()?;
            #[cfg(unix)]
            {
                if let Some(map) = self.map
                    && self.file.is_none()
                    && self.memory.len() > IN_MEMORY - part.len()
                {
                    let mut file = PrivateFile::new(map)?;
                    file.writer.write_all(&self.memory)?;
                    self.memory = Vec::new();
                    self.file = Some(file);
                }
                if let Some(file) = &mut self.file {
                    file.writer.write_all(part)?;
                    continue;
                }
            }
            self.memory.extend_from_slice(part);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        #[cfg(unix)]
        if let Some(file) = &mut self.file {
            return file.writer.flush();
        }
        Ok(())
    }
}

#[cfg(unix)]
struct PrivateFile {
    writer: io::BufWriter<File>,
    reader: File,
    map: MapUpload,
}

#[cfg(unix)]
impl PrivateFile {
    fn new(map: MapUpload) -> io::Result<Self> {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let private = tempfile::Builder::new().permissions(std::fs::Permissions::from_mode(0o400)).tempfile()?;
        let reader = File::open(private.path())?;
        let (writer, path) = private.into_parts();
        path.close()?;
        let original = writer.metadata()?;
        let opened = reader.metadata()?;
        if (original.dev(), original.ino()) != (opened.dev(), opened.ino()) || opened.nlink() != 0 {
            return Err(io::Error::other("Private upload file changed"));
        }
        Ok(Self { writer: io::BufWriter::with_capacity(BLOCK, writer), reader, map })
    }

    fn seal(mut self) -> io::Result<Bytes> {
        self.writer.flush()?;
        drop(self.writer);
        let length = self.reader.metadata()?.len();
        let mapped = Bytes::from_owner(Mapping((self.map)(&UploadFile(self.reader))?));
        if mapped.len() as u64 != length {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Incomplete upload mapping"));
        }
        Ok(mapped)
    }
}

#[cfg(unix)]
struct Mapping(Box<dyn AsRef<[u8]> + Send + Sync>);

#[cfg(unix)]
impl AsRef<[u8]> for Mapping {
    fn as_ref(&self) -> &[u8] {
        self.0.as_ref().as_ref()
    }
}

#[cfg(all(test, unix))]
mod tests;
