//! Encrypted reasoning round-trip.
//!
//! A stateless client can send a reasoning trace back to the server instead of
//! asking the server to remember it. That only works if the trace is opaque to
//! the client and trustworthy to the server, so the trace is sealed with a
//! symmetric key that never leaves this machine.
//!
//! The construction is Fernet's: a version byte, a big-endian timestamp, a
//! random IV, AES-128-CBC with PKCS7 padding, and an HMAC-SHA256 over
//! everything before the tag — encoded as unpadded base64url. The MAC is
//! verified before anything is decrypted, so a forged trace is rejected without
//! the cipher ever seeing attacker-chosen bytes.
//!
//! The key is 32 bytes split in two: the first half signs, the second half
//! encrypts. Keys are created once, at mode 0600, under `~/.oxide`.

use std::fs;
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use aes::Aes128;
use aes::cipher::{BlockDecryptMut, BlockEncryptMut, KeyIvInit, block_padding::Pkcs7};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use hmac::{Hmac, Mac};
use sha2::Sha256;

use oxide_io::OxidePaths;

type HmacSha256 = Hmac<Sha256>;
type CbcEncryptor = cbc::Encryptor<Aes128>;
type CbcDecryptor = cbc::Decryptor<Aes128>;

/// Number of key bytes: 16 to sign with, 16 to encrypt with.
pub const KEY_BYTES: usize = 32;

/// Version byte stamped into every token.
const VERSION: u8 = 0x80;

/// Size of the trailing authentication tag.
const TAG_BYTES: usize = 32;

/// Size of the IV and of a cipher block.
const BLOCK_BYTES: usize = 16;

/// Overhead every token carries: version, timestamp, IV, one padding block and
/// the tag.
const MIN_TOKEN_BYTES: usize = 1 + 8 + BLOCK_BYTES + BLOCK_BYTES + TAG_BYTES;

/// Why a sealed reasoning trace could not be produced or opened.
#[derive(Debug, thiserror::Error)]
pub enum CryptoError {
    /// The OS entropy source refused to produce key or IV bytes.
    #[error("could not read {0} bytes of entropy")]
    Entropy(usize),
    /// The token is not valid base64url.
    #[error("the token is not valid base64url")]
    Decode,
    /// The token decodes but is not shaped like a sealed trace.
    #[error("malformed sealed trace: {0}")]
    Format(&'static str),
    /// The authentication tag did not match, so the token was forged or edited.
    #[error("the sealed trace failed authentication")]
    Mac,
    /// The key file could not be created or read.
    #[error("reasoning key at {path}: {source}")]
    Key {
        /// Where the key was expected.
        path: String,
        /// The underlying I/O failure.
        #[source]
        source: std::io::Error,
    },
    /// The key is readable by other users on this machine.
    #[error("reasoning key at {0} is accessible to other users; expected mode 0600")]
    Permissions(String),
    /// A token is older than the caller allows.
    #[error("sealed trace is {age} s old, past the {max} s limit")]
    Expired {
        /// Age of the trace in seconds.
        age: u64,
        /// The limit the caller set.
        max: u64,
    },
}

/// A sealed trace, opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sealed {
    timestamp: u64,
    payload: Vec<u8>,
}

impl Sealed {
    /// Unix timestamp the trace was sealed at.
    #[must_use]
    pub fn timestamp(&self) -> u64 {
        self.timestamp
    }

    /// The plaintext reasoning trace.
    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// Takes ownership of the plaintext.
    #[must_use]
    pub fn into_payload(self) -> Vec<u8> {
        self.payload
    }
}

/// The symmetric key used to seal and open reasoning traces.
pub struct ReasoningCipher {
    signing: [u8; 16],
    encryption: [u8; 16],
}

impl std::fmt::Debug for ReasoningCipher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The key never appears in a log, not even a prefix of it.
        f.debug_struct("ReasoningCipher").finish_non_exhaustive()
    }
}

impl ReasoningCipher {
    /// Wraps 32 raw key bytes.
    ///
    /// # Errors
    /// Returns [`CryptoError::Format`] when `key` is not [`KEY_BYTES`] long.
    pub fn new(key: &[u8]) -> Result<Self, CryptoError> {
        if key.len() != KEY_BYTES {
            return Err(CryptoError::Format("the key must be exactly 32 bytes"));
        }
        let (signing, encryption) = key.split_at(16);
        let mut cipher = Self {
            signing: [0; 16],
            encryption: [0; 16],
        };
        cipher.signing.copy_from_slice(signing);
        cipher.encryption.copy_from_slice(encryption);
        Ok(cipher)
    }

    /// Generates a fresh key from OS entropy.
    ///
    /// # Errors
    /// Returns [`CryptoError::Entropy`] when the system entropy source fails.
    pub fn generate() -> Result<Self, CryptoError> {
        let mut key = [0u8; KEY_BYTES];
        getrandom::getrandom(&mut key).map_err(|_| CryptoError::Entropy(KEY_BYTES))?;
        Self::new(&key)
    }

    /// Loads the key at `path`, creating it at mode 0600 when absent.
    ///
    /// # Errors
    /// Returns [`CryptoError::Key`] for an unreadable path and
    /// [`CryptoError::Permissions`] when an existing key is group- or
    /// world-accessible.
    pub fn load_or_create(path: &Path) -> Result<Self, CryptoError> {
        match fs::read(path) {
            Ok(bytes) => {
                let mode = fs::metadata(path)
                    .map_err(|source| CryptoError::Key {
                        path: path.display().to_string(),
                        source,
                    })?
                    .permissions()
                    .mode()
                    & 0o777;
                if mode & 0o077 != 0 {
                    return Err(CryptoError::Permissions(path.display().to_string()));
                }
                Self::new(&bytes)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let cipher = Self::generate()?;
                let mut file = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(path)
                    .map_err(|source| CryptoError::Key {
                        path: path.display().to_string(),
                        source,
                    })?;
                let mut key = [0u8; KEY_BYTES];
                key[..16].copy_from_slice(&cipher.signing);
                key[16..].copy_from_slice(&cipher.encryption);
                file.write_all(&key).map_err(|source| CryptoError::Key {
                    path: path.display().to_string(),
                    source,
                })?;
                file.sync_all().map_err(|source| CryptoError::Key {
                    path: path.display().to_string(),
                    source,
                })?;
                Ok(cipher)
            }
            Err(source) => Err(CryptoError::Key {
                path: path.display().to_string(),
                source,
            }),
        }
    }

    /// Loads the key from this machine's `~/.oxide` directory, creating it if
    /// this is the first sealed trace.
    ///
    /// # Errors
    /// Returns an error when the directory or key cannot be created or read.
    pub fn load_or_create_default() -> Result<Self, CryptoError> {
        let paths = OxidePaths::discover().map_err(|error| CryptoError::Key {
            path: "~/.oxide".to_owned(),
            source: std::io::Error::other(error.to_string()),
        })?;
        paths.ensure().map_err(|error| CryptoError::Key {
            path: paths.home.display().to_string(),
            source: std::io::Error::other(error.to_string()),
        })?;
        Self::load_or_create(&paths.home.join("reasoning.key"))
    }

    /// Seals `plaintext` at `timestamp`, returning a base64url token.
    ///
    /// # Errors
    /// Returns [`CryptoError::Entropy`] when the IV cannot be generated.
    pub fn seal(&self, plaintext: &[u8], timestamp: u64) -> Result<String, CryptoError> {
        let mut iv = [0u8; BLOCK_BYTES];
        getrandom::getrandom(&mut iv).map_err(|_| CryptoError::Entropy(BLOCK_BYTES))?;

        let encryptor = CbcEncryptor::new((&self.encryption).into(), (&iv).into());
        let ciphertext = encryptor.encrypt_padded_vec_mut::<Pkcs7>(plaintext);

        let mut token = Vec::with_capacity(MIN_TOKEN_BYTES + plaintext.len());
        token.push(VERSION);
        token.extend_from_slice(&timestamp.to_be_bytes());
        token.extend_from_slice(&iv);
        token.extend_from_slice(&ciphertext);

        let mut mac = HmacSha256::new_from_slice(&self.signing).map_err(|_| CryptoError::Mac)?;
        mac.update(&token);
        token.extend_from_slice(&mac.finalize().into_bytes());

        Ok(URL_SAFE_NO_PAD.encode(&token))
    }

    /// Opens a token sealed by [`seal`](Self::seal).
    ///
    /// The timestamp is returned, not enforced; use
    /// [`open_with_max_age`](Self::open_with_max_age) when a trace must expire.
    ///
    /// # Errors
    /// Returns [`CryptoError::Decode`] for a non-base64url token,
    /// [`CryptoError::Format`] for a token of the wrong shape, and
    /// [`CryptoError::Mac`] when the tag does not match.
    pub fn open(&self, token: &str) -> Result<Sealed, CryptoError> {
        let raw = URL_SAFE_NO_PAD
            .decode(token.trim())
            .map_err(|_| CryptoError::Decode)?;
        if raw.len() < MIN_TOKEN_BYTES {
            return Err(CryptoError::Format("the token is too short"));
        }
        if raw[0] != VERSION {
            return Err(CryptoError::Format("unknown version byte"));
        }

        let (signed, tag) = raw.split_at(raw.len() - TAG_BYTES);
        let mut mac = HmacSha256::new_from_slice(&self.signing).map_err(|_| CryptoError::Mac)?;
        mac.update(signed);
        // Constant-time comparison; a forged trace is rejected before decryption.
        mac.verify_slice(tag).map_err(|_| CryptoError::Mac)?;

        let timestamp = u64::from_be_bytes(
            signed[1..9]
                .try_into()
                .map_err(|_| CryptoError::Format("timestamp"))?,
        );
        let iv: [u8; BLOCK_BYTES] = signed[9..25]
            .try_into()
            .map_err(|_| CryptoError::Format("iv"))?;
        let ciphertext = &signed[25..];

        let decryptor = CbcDecryptor::new((&self.encryption).into(), (&iv).into());
        let payload = decryptor
            .decrypt_padded_vec_mut::<Pkcs7>(ciphertext)
            .map_err(|_| CryptoError::Format("ciphertext padding"))?;

        Ok(Sealed { timestamp, payload })
    }

    /// Opens a token and refuses one older than `max_age_seconds`.
    ///
    /// # Errors
    /// As [`open`](Self::open), plus [`CryptoError::Expired`].
    pub fn open_with_max_age(
        &self,
        token: &str,
        max_age_seconds: u64,
    ) -> Result<Sealed, CryptoError> {
        let sealed = self.open(token)?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_secs());
        // A trace from the future is as untrustworthy as an old one, but the
        // clock is the only witness, so only the age is enforced here.
        let age = now.saturating_sub(sealed.timestamp);
        if age > max_age_seconds {
            return Err(CryptoError::Expired {
                age,
                max: max_age_seconds,
            });
        }
        Ok(sealed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cipher() -> ReasoningCipher {
        let mut key = [0u8; KEY_BYTES];
        for (index, byte) in key.iter_mut().enumerate() {
            *byte = u8::try_from(index).unwrap_or(0).wrapping_mul(7);
        }
        ReasoningCipher::new(&key).expect("cipher")
    }

    #[test]
    fn a_sealed_trace_opens_to_the_original_bytes() {
        let cipher = cipher();
        let payload = b"thought about it, then answered";
        let token = cipher.seal(payload, 1_700_000_000).expect("seal");
        let opened = cipher.open(&token).expect("open");
        assert_eq!(opened.payload(), payload);
        assert_eq!(opened.timestamp(), 1_700_000_000);
        assert_eq!(opened.into_payload(), payload.to_vec());
    }

    #[test]
    fn every_seal_uses_a_fresh_iv() {
        let cipher = cipher();
        let first = cipher.seal(b"same", 1).expect("seal");
        let second = cipher.seal(b"same", 1).expect("seal");
        assert_ne!(first, second, "a repeated IV would leak equality");
    }

    #[test]
    fn an_edited_token_fails_authentication() {
        let cipher = cipher();
        let token = cipher.seal(b"integrity matters", 42).expect("seal");
        let mut raw = URL_SAFE_NO_PAD.decode(&token).expect("decode");
        // Flip a bit inside the ciphertext, leaving the tag untouched.
        let middle = raw.len() / 2;
        raw[middle] ^= 0x01;
        let tampered = URL_SAFE_NO_PAD.encode(&raw);
        assert!(matches!(cipher.open(&tampered), Err(CryptoError::Mac)));
    }

    #[test]
    fn another_key_cannot_open_the_token() {
        let token = cipher().seal(b"secret", 7).expect("seal");
        let mut other = ReasoningCipher::new(&[9u8; KEY_BYTES]).expect("cipher");
        other.signing[0] ^= 0xff;
        assert!(matches!(other.open(&token), Err(CryptoError::Mac)));
    }

    #[test]
    fn malformed_tokens_are_refused() {
        let cipher = cipher();
        // The empty string decodes to zero bytes, then fails the length check.
        assert!(matches!(cipher.open(""), Err(CryptoError::Format(_))));
        assert!(matches!(
            cipher.open("not base64!!"),
            Err(CryptoError::Decode)
        ));
        // Valid base64url, but far too short to be a token.
        assert!(matches!(
            cipher.open(&URL_SAFE_NO_PAD.encode([1u8; 8])),
            Err(CryptoError::Format(_))
        ));
        // Right length, wrong version byte.
        let mut raw = vec![0u8; MIN_TOKEN_BYTES];
        raw[0] = 0x7f;
        assert!(matches!(
            cipher.open(&URL_SAFE_NO_PAD.encode(&raw)),
            Err(CryptoError::Format("unknown version byte"))
        ));
        // A key of the wrong size is refused outright.
        assert!(matches!(
            ReasoningCipher::new(&[0u8; 8]),
            Err(CryptoError::Format(_))
        ));
    }

    #[test]
    fn an_old_trace_is_refused_when_a_max_age_is_set() {
        let cipher = cipher();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_secs());
        let fresh = cipher.seal(b"fresh", now).expect("seal");
        assert!(cipher.open_with_max_age(&fresh, 60).is_ok());
        let stale = cipher
            .seal(b"stale", now.saturating_sub(3_600))
            .expect("seal");
        assert!(matches!(
            cipher.open_with_max_age(&stale, 60),
            Err(CryptoError::Expired { .. })
        ));
    }

    #[test]
    fn the_key_file_is_created_private_and_reloaded() {
        let dir = std::env::temp_dir().join(format!("oxide-crypto-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("temp");
        let path = dir.join("reasoning.key");
        let _ = fs::remove_file(&path);

        let created = ReasoningCipher::load_or_create(&path).expect("create");
        let mode = fs::metadata(&path).expect("metadata").permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        // The same key comes back on the next load, so old traces still open.
        let token = created.seal(b"persisted", 5).expect("seal");
        let reloaded = ReasoningCipher::load_or_create(&path).expect("load");
        assert_eq!(reloaded.open(&token).expect("open").payload(), b"persisted");

        // A key that others can read is refused rather than silently used.
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).expect("chmod");
        assert!(matches!(
            ReasoningCipher::load_or_create(&path),
            Err(CryptoError::Permissions(_))
        ));
        fs::remove_dir_all(&dir).expect("cleanup");
    }
}
