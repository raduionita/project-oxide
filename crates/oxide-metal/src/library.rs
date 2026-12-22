//! Shader libraries and function lookup.

use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLDevice, MTLFunction, MTLLibrary};

use crate::device::Device;
use crate::error::{MetalError, Result};

/// A loaded `metallib`.
pub struct Library {
    raw: Retained<ProtocolObject<dyn MTLLibrary>>,
}

impl Device {
    /// Load a `metallib` image that is already in memory.
    ///
    /// Oxide embeds the compiled library in the binary at build time, so this
    /// never touches the filesystem at startup.
    pub fn library(&self, metallib: &[u8]) -> Result<Library> {
        let data = DispatchData::from_bytes(metallib);
        let raw = self
            .raw()
            .newLibraryWithData_error(&data)
            .map_err(|error| MetalError::Library(format!("{error:?}")))?;
        Ok(Library { raw })
    }
}

impl Library {
    /// Every compute function name in the library.
    #[must_use]
    pub fn function_names(&self) -> Vec<String> {
        self.raw
            .functionNames()
            .iter()
            .map(|name| name.to_string())
            .collect()
    }

    /// Look up a compute function by name.
    pub fn function(&self, name: &str) -> Result<Function> {
        let name = NSString::from_str(name);
        let raw = self
            .raw
            .newFunctionWithName(&name)
            .ok_or_else(|| MetalError::FunctionNotFound(name.to_string()))?;
        Ok(Function { raw })
    }
}

// SAFETY: `MTLLibrary` is immutable after creation and documented as thread-safe.
unsafe impl Send for Library {}
// SAFETY: as above; lookups create their own retained function objects.
unsafe impl Sync for Library {}

impl std::fmt::Debug for Library {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Library")
            .field("functions", &self.raw.functionNames().len())
            .finish_non_exhaustive()
    }
}

/// A single shader entry point.
pub struct Function {
    raw: Retained<ProtocolObject<dyn MTLFunction>>,
}

impl Function {
    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLFunction> {
        &self.raw
    }

    /// Entry-point name.
    #[must_use]
    pub fn name(&self) -> String {
        self.raw.name().to_string()
    }
}

impl std::fmt::Debug for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Function")
            .field("name", &self.name())
            .finish_non_exhaustive()
    }
}
