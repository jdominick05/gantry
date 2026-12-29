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

/// The host's hash of what a pipeline's create info says.
pub type PipelineContent = [u8; 32];

/// Where a looked up pipeline came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineOrigin {
    /// Created from the store's binaries.
    Store,
    /// Created from binaries the driver held itself, which the store was given.
    DriverBinaries,
    /// Created from the old cache without compiling.
    OldCache {
        /// The store was given its binaries.
        saved: bool,
    },
    /// Compiled.
    Compiled {
        /// With capture, where the driver's own cache could not be relied on.
        captured: bool,
    },
}

/// Where a host keeps the binaries. Every method but
/// [`open`](PipelineBinaryStore::open) is called from whichever thread creates a
/// pipeline, several at once.
///
/// A pipeline is named by the driver's `pipeline_key` and by the host's hash of
/// its create info. A record is returned only for both as they were saved. The
/// driver's key is meant to be enough, but a layer or driver that leaves state
/// out of it gives two pipelines one key, and only the hash keeps them apart.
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

    /// The binaries saved for this pipeline, in the order they were saved.
    fn load(&self, pipeline_key: &[u8], content: &PipelineContent) -> Option<Vec<PipelineBinary>>;

    /// Whether a capture of this pipeline would be kept. The host asks before
    /// it has the driver capture one.
    fn wants(&self, pipeline_key: &[u8], content: &PipelineContent) -> bool;

    /// Keep the binaries of a new pipeline. Must not wait for a disk.
    fn save(&self, pipeline_key: &[u8], content: &PipelineContent, binaries: Vec<PipelineBinary>);

    /// A pipeline was made without the store because the host could not hash
    /// its create info. Not expected: it is here to be counted.
    fn unreadable(&self) {}

    /// The host created a shader module although the store is set. It is meant
    /// to create none, since what a module takes is not given back.
    fn module_created(&self) {}

    /// The bytes of a driver pipeline cache that the application saved before
    /// it kept binaries. Asked at most once per host, when the first pipeline
    /// cannot be had from the store; the host then creates what it can from
    /// them without compiling. Must not create pipelines.
    fn old_cache(&self) -> Option<Vec<u8>> {
        None
    }

    /// Where a pipeline that was looked up came from. A pipeline the host could
    /// not hash is not told of here but through
    /// [`PipelineBinaryStore::unreadable`].
    fn made(&self, _origin: PipelineOrigin) {}

    /// The driver would not create a pipeline from what
    /// [`load`](PipelineBinaryStore::load) returned. The pipeline is compiled
    /// instead.
    fn refused(&self, pipeline_key: &[u8], content: &PipelineContent) {
        let _ = (pipeline_key, content);
    }
}
