//! Pipelines an application keeps as the driver's compiled binaries
//! (`VK_KHR_pipeline_binary`), so that no pipeline cache has to hold them in
//! memory. See [`HostGpu::set_pipeline_binary_store`](crate::HostGpu::set_pipeline_binary_store).

use std::io;

/// One binary of a pipeline. A pipeline has one or more, and their order
/// matters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineBinary {
    /// The driver's key of this binary, at most 32 bytes.
    pub key: Vec<u8>,
    /// The bytes, which mean something only to the driver that made them.
    pub data: Vec<u8>,
}

/// Where a host keeps the binaries. Every method but
/// [`open`](PipelineBinaryStore::open) is called from whichever thread creates a
/// pipeline, several at once.
///
/// A record stays valid for as long as the driver key does: nothing about the
/// build of the host or of the application is part of either key.
pub trait PipelineBinaryStore: Send + Sync {
    /// Called once, before the other methods. Records saved under another
    /// `driver_key` are invalid and must never be returned.
    ///
    /// # Errors
    /// When the store cannot be read or made; the host then does not use it.
    fn open(&self, driver_key: &[u8]) -> io::Result<()>;

    /// The binaries saved for `pipeline_key`, in the order they were saved.
    fn load(&self, pipeline_key: &[u8]) -> Option<Vec<PipelineBinary>>;

    /// Whether a capture of `pipeline_key` would be kept. The host asks before
    /// it has the driver capture one.
    fn wants(&self, pipeline_key: &[u8]) -> bool;

    /// Keep the binaries of a new pipeline. Must not wait for a disk.
    fn save(&self, pipeline_key: &[u8], binaries: Vec<PipelineBinary>);

    /// The driver would not create a pipeline from what
    /// [`load`](PipelineBinaryStore::load) returned. The pipeline is compiled
    /// instead.
    fn refused(&self, pipeline_key: &[u8]) {
        let _ = pipeline_key;
    }
}
