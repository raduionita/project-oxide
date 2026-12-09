//! Host memory accounting.
//!
//! On Apple Silicon, Metal allocations live in the same physical memory as the
//! process. `os_proc_available_memory()` is the authoritative headroom when the
//! platform reports it (iOS, app extensions, and apps with a jetsam limit); on
//! plain macOS it returns 0, so we fall back to the VM page counters.

use std::ffi::{CString, c_char, c_int, c_void};
use std::ptr;

use crate::error::{MetalError, Result};

unsafe extern "C" {
    /// Bytes the process can still allocate before the memory-pressure killer
    /// is entitled to act. Available since macOS 10.15; may return 0.
    fn os_proc_available_memory() -> usize;
    fn sysctlbyname(
        name: *const c_char,
        oldp: *mut c_void,
        oldlenp: *mut usize,
        newp: *mut c_void,
        newlen: usize,
    ) -> c_int;
    fn sysconf(name: c_int) -> i64;
    fn mach_host_self() -> u32;
    fn host_statistics64(host: u32, flavor: c_int, info: *mut c_int, count: *mut u32) -> c_int;
}

/// `_SC_PAGESIZE` on Darwin.
const SC_PAGESIZE: c_int = 29;
/// `HOST_VM_INFO64` flavor.
const HOST_VM_INFO64: c_int = 4;
/// `sizeof(vm_statistics64) / sizeof(integer_t)`.
const HOST_VM_INFO64_COUNT: u32 = 38;

/// Mirrors `struct vm_statistics64` from `<mach/vm_statistics.h>`.
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct VmStatistics64 {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    zero_fill_count: u64,
    reactivations: u64,
    pageins: u64,
    pageouts: u64,
    faults: u64,
    cow_faults: u64,
    lookups: u64,
    hits: u64,
    purges: u64,
    purgeable_count: u32,
    speculative_count: u32,
    decompressions: u64,
    compressions: u64,
    swapins: u64,
    swapouts: u64,
    compressor_page_count: u32,
    throttled_count: u32,
    external_page_count: u32,
    internal_page_count: u32,
    total_uncompressed_pages_in_compressor: u64,
}

/// System page size in bytes (16 KiB on Apple Silicon).
#[must_use]
pub fn page_size() -> usize {
    // SAFETY: `sysconf` is thread-safe and has no preconditions.
    let value = unsafe { sysconf(SC_PAGESIZE) };
    if value > 0 { value as usize } else { 16_384 }
}

fn vm_available_bytes() -> Option<u64> {
    let mut stats = VmStatistics64::default();
    let mut count = HOST_VM_INFO64_COUNT;
    // SAFETY: `stats` is exactly the layout and size `host_statistics64`
    // expects for HOST_VM_INFO64, and `count` carries that size in 32-bit
    // words. The port is the process's host port.
    let rc = unsafe {
        host_statistics64(
            mach_host_self(),
            HOST_VM_INFO64,
            (&raw mut stats).cast::<c_int>(),
            &raw mut count,
        )
    };
    if rc != 0 || count == 0 {
        return None;
    }
    let page = page_size() as u64;
    let pages = u64::from(stats.free_count)
        + u64::from(stats.inactive_count)
        + u64::from(stats.speculative_count)
        + u64::from(stats.purgeable_count);
    Some(pages * page)
}

/// Bytes still available to this process.
///
/// Uses the kernel's per-process answer when it is meaningful, otherwise the
/// reclaimable page count (free + inactive + speculative + purgeable).
#[must_use]
pub fn available_memory() -> u64 {
    // SAFETY: no arguments, no preconditions.
    let proc_limit = unsafe { os_proc_available_memory() as u64 };
    if proc_limit > 0 {
        return proc_limit;
    }
    vm_available_bytes().unwrap_or(0)
}

/// Resident set size of this process, in bytes.
///
/// `PROC_PIDTASKINFO` is what the memory-pressure killer looks at, so this is
/// the number the ledger must predict: a model that fits on paper but not in
/// `pti_resident_size` was never admissible.
#[must_use]
pub fn resident_memory() -> u64 {
    let mut info: libc::proc_taskinfo = unsafe { std::mem::zeroed() };
    let Ok(size) = libc::c_int::try_from(std::mem::size_of::<libc::proc_taskinfo>()) else {
        return 0;
    };
    // SAFETY: `info` is a correctly sized, properly aligned out-buffer for the
    // PROC_PIDTASKINFO flavour, and the kernel writes at most `size` bytes.
    let written = unsafe {
        libc::proc_pidinfo(
            libc::getpid(),
            libc::PROC_PIDTASKINFO,
            0,
            (&raw mut info).cast(),
            size,
        )
    };
    if written == size {
        info.pti_resident_size
    } else {
        0
    }
}

fn sysctl_u64(name: &'static str) -> Result<u64> {
    let cname = CString::new(name).map_err(|_| MetalError::Sysctl {
        name,
        reason: "name contains a NUL byte".into(),
    })?;
    let mut value: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    // SAFETY: `cname` is NUL-terminated, `value`/`size` describe a valid
    // out-buffer of the advertised length, and no input is passed.
    let rc = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            (&raw mut value).cast::<c_void>(),
            &raw mut size,
            ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return Err(MetalError::Sysctl {
            name,
            reason: std::io::Error::last_os_error().to_string(),
        });
    }
    Ok(value)
}

/// Total physical memory in bytes.
pub fn physical_memory() -> Result<u64> {
    sysctl_u64("hw.memsize")
}

/// Snapshot used by the memory widget and the governor.
#[derive(Debug, Clone, Copy)]
pub struct MemoryInfo {
    /// Installed RAM.
    pub total: u64,
    /// Headroom the kernel is willing to give us right now.
    pub available: u64,
}

impl MemoryInfo {
    /// Read both numbers.
    pub fn read() -> Result<Self> {
        Ok(Self {
            total: physical_memory()?,
            available: available_memory(),
        })
    }

    /// Fraction of RAM currently available, 0..=1.
    #[must_use]
    pub fn available_fraction(self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.available as f64 / self.total as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_size_is_a_power_of_two() {
        let page = page_size();
        assert!(page >= 4096);
        assert!(page.is_power_of_two());
    }

    #[test]
    fn physical_memory_is_plausible() {
        let total = physical_memory().unwrap();
        assert!(total >= 8 * (1u64 << 30), "unexpectedly small RAM: {total}");
    }

    #[test]
    fn resident_memory_is_plausible() {
        let resident = resident_memory();
        let page = page_size() as u64;
        assert!(resident >= page, "unexpectedly small RSS: {resident}");
        assert!(resident <= physical_memory().unwrap());
    }

    #[test]
    fn available_memory_is_positive_and_bounded() {
        let available = available_memory();
        let total = physical_memory().unwrap();
        assert!(available > 0, "no available memory reported");
        assert!(available <= total, "{available} > {total}");
    }
}
