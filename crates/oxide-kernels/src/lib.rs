//! Shader build products.
//!
//! `metal/**/*.metal` is compiled into a single `default.metallib` by `build.rs`.
//! Kernels are looked up by name at run time; nothing here exposes a per-kernel
//! Rust API yet (that arrives with the signature manifest in Phase 1).

#![deny(unsafe_code)]

include!(concat!(env!("OUT_DIR"), "/metallib.rs"));

/// 64-bit FNV-1a digest of every shader source compiled into [`METALLIB`].
///
/// Matches the digest written to `kernels.lock`. All-zero means the build machine
/// had no Metal toolchain and [`METALLIB`] is `None`.
pub const DIGEST: u64 = parse_digest(env!("OXIDE_KERNEL_DIGEST"));

/// True when a compiled library is embedded in this build.
#[must_use]
pub const fn available() -> bool {
    METALLIB.is_some()
}

const fn parse_digest(text: &str) -> u64 {
    let bytes = text.as_bytes();
    let mut value = 0u64;
    let mut i = 0;
    while i < bytes.len() {
        let digit = match bytes[i] {
            b'0'..=b'9' => (bytes[i] - b'0') as u64,
            b'a'..=b'f' => (bytes[i] - b'a' + 10) as u64,
            b'A'..=b'F' => (bytes[i] - b'A' + 10) as u64,
            _ => break,
        };
        value = value * 16 + digit;
        i += 1;
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_parses_hex() {
        assert_eq!(parse_digest("00000000000000ff"), 255);
        assert_eq!(parse_digest("zz"), 0);
    }

    #[test]
    fn library_presence_matches_digest() {
        assert_eq!(available(), DIGEST != 0);
    }
}
