//! Shared events used to order work across two command queues.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLDevice, MTLSharedEvent};

use crate::device::Device;
use crate::error::{MetalError, Result};

/// A device-wide event that two queues can signal and wait on.
pub struct SharedEvent {
    raw: Retained<ProtocolObject<dyn MTLSharedEvent>>,
}

impl Device {
    /// Create a shared event for cross-queue ordering.
    ///
    /// # Errors
    /// Returns [`MetalError::SharedEvent`] when the driver refuses.
    pub fn shared_event(&self) -> Result<SharedEvent> {
        let raw = self.raw().newSharedEvent().ok_or(MetalError::SharedEvent)?;
        Ok(SharedEvent { raw })
    }
}

impl SharedEvent {
    /// Latest value the event has been signalled with.
    #[must_use]
    pub fn value(&self) -> u64 {
        self.raw.signaledValue()
    }

    /// Signal from the CPU side.
    pub fn signal(&self, value: u64) {
        self.raw.setSignaledValue(value);
    }

    /// Block the CPU until the event reaches `value`.
    #[must_use]
    pub fn wait(&self, value: u64, milliseconds: u64) -> bool {
        self.raw
            .waitUntilSignaledValue_timeoutMS(value, milliseconds)
    }

    /// The underlying Objective-C object. Used by sibling modules only.
    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
        &self.raw
    }
}

impl std::fmt::Debug for SharedEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedEvent")
            .field("value", &self.value())
            .finish_non_exhaustive()
    }
}
