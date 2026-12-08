//! Human-friendly byte size parsing (`32G`, `1.5GiB`, `512M`).

use oxide_tensor::Bytes;

/// Parses a size string into bytes.
///
/// Accepted suffixes are `B`, `K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`,
/// `T`/`TB`/`TiB`, case-insensitive. `KB`/`MB`/`GB` are treated as binary
/// multiples, matching how macOS reports unified memory.
#[must_use]
pub fn parse_size(input: &str) -> Option<Bytes> {
    let s = input.trim();
    if s.is_empty() {
        return None;
    }
    let split = s
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '_'))
        .unwrap_or(s.len());
    let (number, suffix) = s.split_at(split);
    let number: f64 = number.replace('_', "").parse().ok()?;
    if !number.is_finite() || number < 0.0 {
        return None;
    }
    let multiplier = match suffix.trim().to_ascii_uppercase().as_str() {
        "" | "B" => 1.0,
        "K" | "KB" | "KIB" => 1024.0,
        "M" | "MB" | "MIB" => 1024.0 * 1024.0,
        "G" | "GB" | "GIB" => 1024.0 * 1024.0 * 1024.0,
        "T" | "TB" | "TIB" => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    Some(Bytes((number * multiplier) as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_common_forms() {
        assert_eq!(parse_size("32G"), Some(Bytes::from_gib(32.0)));
        assert_eq!(parse_size("32 GiB"), Some(Bytes::from_gib(32.0)));
        assert_eq!(parse_size("512M"), Some(Bytes(512 * 1024 * 1024)));
        assert_eq!(parse_size("1024"), Some(Bytes(1024)));
        assert_eq!(parse_size("1.5GB"), Some(Bytes::from_gib(1.5)));
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse_size("").is_none());
        assert!(parse_size("lots").is_none());
        assert!(parse_size("12XB").is_none());
    }
}
