use std::io::{self, Write};
use std::sync::Arc;

use futures::stream::unfold;
use tokio::sync::mpsc::{self, Sender};
use tokio::task::JoinHandle;
use tokio_util::bytes::Bytes;
use tokio_util::sync::CancellationToken;

use super::{BLOCK, IN_MEMORY};

pub(crate) struct Measure<'a> {
    cancel: &'a CancellationToken,
    prefix: Vec<u8>,
    length: usize,
}

impl<'a> Measure<'a> {
    pub(crate) fn new(cancel: &'a CancellationToken) -> Self {
        Self { cancel, prefix: Vec::new(), length: 0 }
    }

    pub(crate) fn finish(self) -> Result<Bytes, usize> {
        if self.length <= IN_MEMORY { Ok(Bytes::from(self.prefix)) } else { Err(self.length) }
    }
}

impl Write for Measure<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        check_cancelled(self.cancel)?;
        let length = self.length.checked_add(bytes.len()).ok_or_else(|| io::Error::other("Upload length overflow"))?;
        if length <= IN_MEMORY {
            self.prefix.extend_from_slice(bytes);
        } else if self.length <= IN_MEMORY {
            self.prefix = Vec::new();
        }
        self.length = length;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        check_cancelled(self.cancel)
    }
}

type Encode = dyn Fn(&mut dyn Write) -> Result<(), String> + Send + Sync;

pub(crate) struct Body {
    length: usize,
    encode: Arc<Encode>,
}

impl Body {
    pub(crate) fn new(
        length: usize,
        encode: impl Fn(&mut dyn Write) -> Result<(), String> + Send + Sync + 'static,
    ) -> Self {
        Self { length, encode: Arc::new(encode) }
    }

    pub(in crate::request) fn length(&self) -> usize {
        self.length
    }

    pub(in crate::request) fn start(&self, cancel: &CancellationToken) -> (reqwest::Body, Producer) {
        let stop = cancel.child_token();
        let (sender, receiver) = mpsc::channel(1);
        let mut output = Pipe { sender, block: Vec::with_capacity(BLOCK), remaining: self.length, stop: stop.clone() };
        let encode = self.encode.clone();
        let task = tokio::task::spawn_blocking(move || {
            let result = encode(&mut output).map_err(io::Error::other).and_then(|()| output.finish());
            if let Err(error) = result {
                let _ = output.send(Err(error));
            }
        });
        let body = reqwest::Body::wrap_stream(unfold(receiver, |mut receiver| async move {
            Some((receiver.recv().await?, receiver))
        }));
        (body, Producer { stop, task })
    }
}

pub(in crate::request) struct Producer {
    stop: CancellationToken,
    task: JoinHandle<()>,
}

impl Producer {
    pub(in crate::request) async fn finish(mut self) -> Result<(), tokio::task::JoinError> {
        self.stop.cancel();
        self.task.abort();
        match (&mut self.task).await {
            Err(error) if error.is_cancelled() => Ok(()),
            result => result,
        }
    }
}

impl Drop for Producer {
    fn drop(&mut self) {
        self.stop.cancel();
        self.task.abort();
    }
}

struct Pipe {
    sender: Sender<io::Result<Bytes>>,
    block: Vec<u8>,
    remaining: usize,
    stop: CancellationToken,
}

impl Pipe {
    fn send(&self, chunk: io::Result<Bytes>) -> io::Result<()> {
        tokio::runtime::Handle::current().block_on(async {
            tokio::select! {
                biased;
                _ = self.stop.cancelled() => check_cancelled(&self.stop),
                result = self.sender.send(chunk) => result.map_err(|_| io::ErrorKind::BrokenPipe.into()),
            }
        })
    }

    fn finish(&mut self) -> io::Result<()> {
        if self.remaining != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Upload shorter than Content-Length"));
        }
        self.flush()
    }
}

impl Write for Pipe {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.remaining = self
            .remaining
            .checked_sub(bytes.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Upload exceeds Content-Length"))?;
        let mut rest = bytes;
        while !rest.is_empty() {
            check_cancelled(&self.stop)?;
            if self.sender.is_closed() {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            let count = rest.len().min(BLOCK - self.block.len());
            self.block.extend_from_slice(&rest[..count]);
            rest = &rest[count..];
            if self.block.len() == BLOCK {
                self.flush()?;
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.block.is_empty() {
            let bytes = Bytes::from(std::mem::take(&mut self.block));
            self.send(Ok(bytes))?;
            self.block = Vec::with_capacity(BLOCK);
        }
        Ok(())
    }
}

fn check_cancelled(cancel: &CancellationToken) -> io::Result<()> {
    if cancel.is_cancelled() { Err(io::Error::other("Request was aborted")) } else { Ok(()) }
}

#[cfg(test)]
mod tests;
