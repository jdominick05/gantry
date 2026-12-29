//! V4: the neutral error type every `HostGpu` method returns.
//!
//! The crate has no dependencies, so there is no `thiserror` here: `GpuError`
//! is a plain enum with a hand-written [`Display`](core::fmt::Display) and an
//! [`Error`](std::error::Error) implementation. Reasons are `&'static str` so
//! an error never allocates and can cross a thread boundary unchanged.

use core::fmt;

/// A GPU host operation that failed.
///
/// The set is deliberately small: a caller that has to distinguish more than
/// these is asking a question the neutral seam does not answer, and should get
/// its answer from the host-specific layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GpuError {
    /// The device could not satisfy an allocation.
    OutOfMemory,
    /// The device was removed, reset or lost.
    DeviceLost,
    /// The id was never minted, has been destroyed, or its generation is stale.
    InvalidHandle,
    /// The arguments are well-formed Rust but meaningless to the API; the
    /// string names the rule that was broken.
    InvalidArgument(&'static str),
    /// The device or this version of the API cannot express the request; the
    /// string names the capability.
    Unsupported(&'static str),
    /// A value is outside the range the resource or the device allows.
    OutOfRange,
    /// A wait did not reach its value before the timeout.
    Timeout,
    /// The presentation surface went away (window closed, monitor removed).
    SurfaceLost,
    /// The swapchain no longer matches its surface; recreate or resize it.
    OutOfDate,
    /// The host was shut down by its owner and takes no more calls. The device
    /// itself is fine: nothing was lost and there is no fault to report.
    ///
    /// A caller that treats [`GpuError::DeviceLost`] as "no more work will run,
    /// so stop waiting and release" should treat this the same way, and must
    /// not report it as a fault. No host in this workspace returns it; it is
    /// for a wrapper that closes a host while its callers still hold it.
    HostClosed,
}

impl GpuError {
    /// The static reason string, without the category prefix.
    ///
    /// For [`GpuError::InvalidArgument`] and [`GpuError::Unsupported`] this is
    /// the `what` the host supplied; every other variant has a fixed message.
    pub const fn message(self) -> &'static str {
        match self {
            GpuError::OutOfMemory => "out of memory",
            GpuError::DeviceLost => "device lost",
            GpuError::InvalidHandle => "invalid handle",
            GpuError::InvalidArgument(what) | GpuError::Unsupported(what) => what,
            GpuError::OutOfRange => "value out of range",
            GpuError::Timeout => "wait timed out",
            GpuError::SurfaceLost => "surface lost",
            GpuError::OutOfDate => "swapchain out of date",
            GpuError::HostClosed => {
                "the host was shut down by its owner; the device itself is fine"
            }
        }
    }

    /// Whether retrying the same call unchanged can succeed.
    ///
    /// Only [`GpuError::OutOfDate`] and [`GpuError::Timeout`] are transient for
    /// the same call; a lost device needs a new device, not a new attempt, and
    /// a closed host stays closed.
    pub const fn is_transient(self) -> bool {
        matches!(self, GpuError::OutOfDate | GpuError::Timeout)
    }
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::InvalidArgument(what) => write!(f, "invalid argument: {what}"),
            GpuError::Unsupported(what) => write!(f, "unsupported: {what}"),
            other => f.write_str(other.message()),
        }
    }
}

impl std::error::Error for GpuError {}

/// The result type every [`HostGpu`](crate::HostGpu) method returns.
pub type GpuResult<T> = Result<T, GpuError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_names_the_category_and_the_reason() {
        assert_eq!(
            GpuError::Unsupported("mesh shaders").to_string(),
            "unsupported: mesh shaders"
        );
        assert_eq!(
            GpuError::InvalidArgument("zero extent").to_string(),
            "invalid argument: zero extent"
        );
        assert_eq!(GpuError::OutOfMemory.to_string(), "out of memory");
        // The trait object stays usable through `&dyn Error`.
        let boxed: Box<dyn std::error::Error> = Box::new(GpuError::DeviceLost);
        assert_eq!(boxed.to_string(), "device lost");
    }

    #[test]
    fn only_out_of_date_and_timeout_are_transient() {
        assert!(GpuError::OutOfDate.is_transient());
        assert!(GpuError::Timeout.is_transient());
        assert!(!GpuError::OutOfMemory.is_transient());
        assert!(!GpuError::InvalidArgument("x").is_transient());
        assert!(!GpuError::HostClosed.is_transient());
    }
}
