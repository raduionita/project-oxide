//! Hugging Face `tokenizer.json` support.
//!
//! The target checkpoints use byte-level BPE: the text is split by a regex,
//! each byte of a split is mapped to a printable glyph, and adjacent glyphs are
//! merged by rank. This module implements exactly that subset and refuses other
//! model types instead of guessing. Added tokens are matched before the
//! pre-tokenizer, which is how special tokens survive BPE.
//!
//! Decoding is the inverse: glyphs become bytes, bytes become UTF-8, and added
//! tokens contribute their literal content. Strict decoding reports invalid
//! UTF-8 rather than silently replacing it; [`Tokenizer::decode_lossy`] exists
//! for streaming frontends that must never fail.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde::Deserialize;
use serde_json::Value;

const GPT2_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?\p{L}+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Everything the tokenizer can reject.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    /// `tokenizer.json` could not be read.
    #[error("i/o error at {path}: {source}")]
    Io {
        /// File that failed.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },

    /// `tokenizer.json` is not valid JSON for this schema.
    #[error("invalid tokenizer json at {path}: {source}")]
    Json {
        /// File that failed.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: serde_json::Error,
    },

    /// Only BPE models are implemented.
    #[error("unsupported tokenizer model type `{0}` (only BPE is implemented)")]
    UnsupportedModel(String),

    /// A pre-tokenizer kind this engine does not implement.
    #[error("unsupported pre-tokenizer: {0}")]
    UnsupportedPreTokenizer(String),

    /// A normalizer this engine does not implement.
    #[error("unsupported normalizer: {0}")]
    UnsupportedNormalizer(String),

    /// A decoder this engine does not implement.
    #[error("unsupported decoder: {0}")]
    UnsupportedDecoder(String),

    /// A pre-tokenizer regex is not valid.
    #[error("invalid pre-tokenizer regex: {0}")]
    Regex(String),

    /// A merge entry is malformed.
    #[error("invalid BPE merge entry `{0}`")]
    InvalidMerge(String),

    /// A symbol produced by BPE has no id.
    #[error("token `{0}` is not in the vocabulary")]
    UnknownToken(String),

    /// An id has no token.
    #[error("token id {0} is not in the vocabulary")]
    UnknownId(u32),

    /// Decoded bytes are not valid UTF-8.
    #[error("decoded bytes are not valid UTF-8: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
}

#[derive(Deserialize)]
struct TokenizerJson {
    model: ModelJson,
    #[serde(default)]
    pre_tokenizer: Option<Value>,
    #[serde(default)]
    normalizer: Option<Value>,
    #[serde(default)]
    decoder: Option<Value>,
    #[serde(default)]
    added_tokens: Vec<AddedTokenJson>,
}

#[derive(Deserialize)]
struct ModelJson {
    #[serde(rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<Value>,
}

#[derive(Deserialize)]
struct AddedTokenJson {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Clone)]
struct AddedToken {
    content: String,
    id: u32,
}

impl AddedToken {
    fn new(content: String, id: u32) -> Self {
        Self { content, id }
    }
}

/// A tokenizer loaded from a `tokenizer.json` file.
#[derive(Clone)]
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<Option<String>>,
    merges: HashMap<(String, String), u32>,
    added: Vec<AddedToken>,
    added_ids: HashSet<u32>,
    special_ids: HashSet<u32>,
    split: Option<Regex>,
    normalizer: Normalizer,
    byte_level: bool,
    decode_byte_level: bool,
}

impl Tokenizer {
    /// Load `<dir>/tokenizer.json`.
    pub fn from_dir(dir: &Path) -> Result<Self, TokenizerError> {
        Self::from_path(&dir.join("tokenizer.json"))
    }

    /// Build a tokenizer from GGUF tokenizer metadata.
    ///
    /// # Errors
    /// Returns an error for non-GPT-2 tokenizer families or missing vocabularies.
    pub fn from_gguf(file: &crate::gguf::GgufFile) -> Result<Self, TokenizerError> {
        let model = file
            .string("tokenizer.ggml.model")
            .unwrap_or("gpt2")
            .to_string();
        if model != "gpt2" {
            return Err(TokenizerError::UnsupportedModel(model));
        }
        if let Some(profile) = file.string("tokenizer.ggml.pre") {
            if profile != "qwen2" && profile != "qwen4" && profile != "gpt2" {
                return Err(TokenizerError::UnsupportedPreTokenizer(profile.to_string()));
            }
        }
        let tokens = file.array("tokenizer.ggml.tokens").ok_or_else(|| {
            TokenizerError::UnsupportedPreTokenizer("missing token vocabulary".into())
        })?;
        let token_types = file.array("tokenizer.ggml.token_type");
        let mut tokenizer = Self {
            vocab: HashMap::new(),
            id_to_token: Vec::new(),
            merges: HashMap::new(),
            added: Vec::new(),
            added_ids: HashSet::new(),
            special_ids: HashSet::new(),
            split: Some(
                Regex::new(GPT2_PATTERN)
                    .map_err(|error| TokenizerError::Regex(error.to_string()))?,
            ),
            normalizer: Normalizer::Identity,
            byte_level: true,
            decode_byte_level: true,
        };
        for (id, token) in tokens.iter().enumerate() {
            let Some(content) = token.as_str() else {
                continue;
            };
            tokenizer.insert_vocab(content.to_string(), id as u32);
            let kind = token_types
                .and_then(|types| types.get(id))
                .and_then(crate::gguf::GgufValue::as_i64)
                .unwrap_or(1);
            let known_marker = matches!(
                content,
                "<|im_start|>"
                    | "<|im_end|>"
                    | "<|endoftext|>"
                    | "<|end_of_text|>"
                    | "<|eot_id|>"
                    | "<|start_header_id|>"
                    | "<|end_header_id|>"
            );
            if kind == 3 || kind == 4 || known_marker {
                tokenizer.added_ids.insert(id as u32);
                tokenizer.special_ids.insert(id as u32);
                tokenizer
                    .added
                    .push(AddedToken::new(content.to_string(), id as u32));
            }
        }
        if let Some(merges) = file.array("tokenizer.ggml.merges") {
            for (index, entry) in merges.iter().enumerate() {
                let Some(text) = entry.as_str() else {
                    continue;
                };
                let Some((left, right)) = text.split_once(' ') else {
                    return Err(TokenizerError::InvalidMerge(text.to_string()));
                };
                tokenizer
                    .merges
                    .entry((left.to_string(), right.to_string()))
                    .or_insert(index as u32);
            }
        }
        tokenizer
            .added
            .sort_by_key(|token| std::cmp::Reverse(token.content.len()));
        Ok(tokenizer)
    }

    /// Load a `tokenizer.json` file.
    pub fn from_path(path: &Path) -> Result<Self, TokenizerError> {
        let bytes = std::fs::read(path).map_err(|source| TokenizerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_json_bytes(&bytes, path)
    }

    /// Load from JSON already in memory. `path` is only used in diagnostics.
    pub fn from_json_bytes(bytes: &[u8], path: &Path) -> Result<Self, TokenizerError> {
        let parsed: TokenizerJson =
            serde_json::from_slice(bytes).map_err(|source| TokenizerError::Json {
                path: path.to_path_buf(),
                source,
            })?;
        Self::from_parsed(parsed)
    }

    /// Load from a JSON string.
    pub fn from_json_str(text: &str) -> Result<Self, TokenizerError> {
        let parsed: TokenizerJson =
            serde_json::from_str(text).map_err(|source| TokenizerError::Json {
                path: PathBuf::from("<memory>"),
                source,
            })?;
        Self::from_parsed(parsed)
    }

    fn from_parsed(parsed: TokenizerJson) -> Result<Self, TokenizerError> {
        let TokenizerJson {
            model,
            pre_tokenizer,
            normalizer,
            decoder,
            added_tokens,
        } = parsed;

        let normalizer = parse_normalizer(normalizer.as_ref())?;

        let ModelJson {
            kind,
            vocab,
            merges,
        } = model;
        match kind.as_deref() {
            Some("BPE") => {}
            Some(other) => return Err(TokenizerError::UnsupportedModel(other.to_string())),
            None => {
                return Err(TokenizerError::UnsupportedModel(
                    "missing model type".into(),
                ));
            }
        }

        let mut tokenizer = Self {
            vocab: HashMap::new(),
            id_to_token: Vec::new(),
            merges: HashMap::new(),
            added: Vec::new(),
            added_ids: HashSet::new(),
            special_ids: HashSet::new(),
            split: None,
            normalizer,
            byte_level: false,
            decode_byte_level: false,
        };

        for (token, id) in vocab {
            tokenizer.insert_vocab(token, id);
        }

        for entry in &merges {
            let Some((left, right)) = parse_merge(entry)? else {
                continue;
            };
            let rank = tokenizer.merges.len() as u32;
            tokenizer.merges.entry((left, right)).or_insert(rank);
        }

        for added in added_tokens {
            let id = added.id;
            tokenizer.insert_vocab(added.content.clone(), id);
            tokenizer.added_ids.insert(id);
            if added.special {
                tokenizer.special_ids.insert(id);
            }
            tokenizer.added.push(AddedToken::new(added.content, id));
        }
        // Longest content first so overlapping added tokens resolve greedily.
        tokenizer
            .added
            .sort_by_key(|token| std::cmp::Reverse(token.content.len()));

        if let Some(pre_tokenizer) = pre_tokenizer.as_ref() {
            tokenizer.parse_pre_tokenizer(pre_tokenizer)?;
        }
        if let Some(decoder) = decoder.as_ref() {
            tokenizer.parse_decoder(decoder)?;
        }
        Ok(tokenizer)
    }

    fn insert_vocab(&mut self, token: String, id: u32) {
        let index = id as usize;
        if self.id_to_token.len() <= index {
            self.id_to_token.resize(index + 1, None);
        }
        if self.id_to_token[index].is_none() {
            self.id_to_token[index] = Some(token.clone());
        }
        self.vocab.entry(token).or_insert(id);
    }

    fn parse_pre_tokenizer(&mut self, value: &Value) -> Result<(), TokenizerError> {
        if value.is_null() {
            return Ok(());
        }
        let Some(object) = value.as_object() else {
            return Err(TokenizerError::UnsupportedPreTokenizer(value.to_string()));
        };
        let kind = object
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match kind {
            "Sequence" => {
                let items = object
                    .get("pretokenizers")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        TokenizerError::UnsupportedPreTokenizer(
                            "Sequence without pretokenizers".into(),
                        )
                    })?;
                for item in items {
                    self.parse_pre_tokenizer(item)?;
                }
            }
            "Split" => {
                let pattern = object
                    .get("pattern")
                    .and_then(pattern_text)
                    .ok_or_else(|| {
                        TokenizerError::UnsupportedPreTokenizer("Split without pattern".into())
                    })?;
                let regex = Regex::new(&pattern)
                    .map_err(|error| TokenizerError::Regex(format!("`{pattern}`: {error}")))?;
                self.split = Some(regex);
            }
            "ByteLevel" => {
                self.byte_level = true;
                let use_regex = object
                    .get("use_regex")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                if use_regex && self.split.is_none() {
                    self.split = Some(
                        Regex::new(GPT2_PATTERN)
                            .map_err(|error| TokenizerError::Regex(error.to_string()))?,
                    );
                }
            }
            other => {
                return Err(TokenizerError::UnsupportedPreTokenizer(other.to_string()));
            }
        }
        Ok(())
    }

    fn parse_decoder(&mut self, value: &Value) -> Result<(), TokenizerError> {
        if value.is_null() {
            return Ok(());
        }
        let Some(object) = value.as_object() else {
            return Err(TokenizerError::UnsupportedDecoder(value.to_string()));
        };
        let kind = object
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match kind {
            "Sequence" => {
                let items = object
                    .get("decoders")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        TokenizerError::UnsupportedDecoder("Sequence without decoders".into())
                    })?;
                for item in items {
                    self.parse_decoder(item)?;
                }
            }
            "ByteLevel" => self.decode_byte_level = true,
            "Fuse" => {}
            other => return Err(TokenizerError::UnsupportedDecoder(other.to_string())),
        }
        Ok(())
    }

    /// Number of ids, including gaps in a sparse vocabulary.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Token text for an id.
    #[must_use]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).and_then(Option::as_deref)
    }

    /// Id for exact token text.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Whether the tokenizer maps bytes to printable glyphs.
    #[must_use]
    pub fn is_byte_level(&self) -> bool {
        self.byte_level
    }

    /// Whether an id is marked special in `tokenizer.json`.
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    /// Encode text into token ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut out = Vec::new();
        let mut segment_start = 0;
        let mut index = 0;
        while index < text.len() {
            if let Some((length, id)) = self.match_added(&text[index..]) {
                if segment_start < index {
                    self.encode_segment(&text[segment_start..index], &mut out)?;
                }
                out.push(id);
                index += length;
                segment_start = index;
            } else {
                index += text[index..].chars().next().map_or(1, char::len_utf8);
            }
        }
        if segment_start < text.len() {
            self.encode_segment(&text[segment_start..], &mut out)?;
        }
        Ok(out)
    }

    fn match_added(&self, rest: &str) -> Option<(usize, u32)> {
        self.added.iter().find_map(|token| {
            rest.starts_with(&token.content)
                .then_some((token.content.len(), token.id))
        })
    }

    fn encode_segment(&self, segment: &str, out: &mut Vec<u32>) -> Result<(), TokenizerError> {
        // Unicode form is applied to the run between added tokens, as HF does.
        let normalized = self.normalizer.apply(segment);
        let pieces = self.split_segment(&normalized)?;
        for piece in pieces {
            if piece.is_empty() {
                continue;
            }
            let mapped: String = if self.byte_level {
                piece.bytes().map(byte_to_char).collect()
            } else {
                piece.to_string()
            };
            out.extend(self.bpe(&mapped)?);
        }
        Ok(())
    }

    fn split_segment<'a>(&self, segment: &'a str) -> Result<Vec<&'a str>, TokenizerError> {
        let Some(regex) = self.split.as_ref() else {
            return Ok(vec![segment]);
        };
        let mut pieces = Vec::new();
        let mut last = 0;
        for found in regex.find_iter(segment) {
            let found = found.map_err(|error| TokenizerError::Regex(error.to_string()))?;
            if found.start() > last {
                // Keep gaps instead of dropping text: a custom pattern that
                // does not cover every byte must not silently lose input.
                pieces.push(&segment[last..found.start()]);
            }
            pieces.push(&segment[found.start()..found.end()]);
            last = found.end();
        }
        if last < segment.len() {
            pieces.push(&segment[last..]);
        }
        Ok(pieces)
    }

    fn bpe(&self, piece: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut symbols: Vec<String> = piece.chars().map(String::from).collect();
        while symbols.len() > 1 {
            let mut best: Option<(u32, usize, String, String)> = None;
            for pair in symbols.windows(2) {
                let key = (pair[0].clone(), pair[1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if best
                        .as_ref()
                        .is_none_or(|(best_rank, ..)| rank < *best_rank)
                    {
                        best = Some((rank, 0, key.0, key.1));
                    }
                }
            }
            let Some((_, _, left, right)) = best else {
                break;
            };
            let mut merged = Vec::with_capacity(symbols.len());
            let mut index = 0;
            while index < symbols.len() {
                if index + 1 < symbols.len()
                    && symbols[index] == left
                    && symbols[index + 1] == right
                {
                    merged.push(format!("{left}{right}"));
                    index += 2;
                } else {
                    merged.push(symbols[index].clone());
                    index += 1;
                }
            }
            symbols = merged;
        }
        symbols
            .iter()
            .map(|symbol| {
                self.vocab
                    .get(symbol)
                    .copied()
                    .ok_or_else(|| TokenizerError::UnknownToken(symbol.clone()))
            })
            .collect()
    }

    /// Decode token ids, failing on unknown ids or invalid UTF-8.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.decode_impl(ids, false)
    }

    /// Decode token ids, dropping ids marked special.
    pub fn decode_skip_special(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.decode_impl(ids, true)
    }

    /// Decode token ids, replacing invalid UTF-8 instead of failing.
    #[must_use]
    pub fn decode_lossy(&self, ids: &[u32]) -> String {
        self.decode_bytes(ids, false)
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .unwrap_or_default()
    }

    fn decode_impl(&self, ids: &[u32], skip_special: bool) -> Result<String, TokenizerError> {
        let bytes = self.decode_bytes(ids, skip_special)?;
        Ok(String::from_utf8(bytes)?)
    }

    fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Result<Vec<u8>, TokenizerError> {
        let mut bytes = Vec::new();
        for &id in ids {
            if skip_special && self.special_ids.contains(&id) {
                continue;
            }
            let token = self.id_to_token(id).ok_or(TokenizerError::UnknownId(id))?;
            if self.added_ids.contains(&id) {
                bytes.extend_from_slice(token.as_bytes());
            } else if self.decode_byte_level {
                for character in token.chars() {
                    let byte = char_to_byte(character)
                        .ok_or_else(|| TokenizerError::UnknownToken(character.to_string()))?;
                    bytes.push(byte);
                }
            } else {
                bytes.extend_from_slice(token.as_bytes());
            }
        }
        Ok(bytes)
    }
}

fn pattern_text(value: &Value) -> Option<String> {
    value
        .get("Regex")
        .and_then(Value::as_str)
        .or_else(|| value.as_str())
        .map(ToString::to_string)
}

/// The Unicode form a tokenizer asks for before splitting.
#[derive(Clone, Debug, Default)]
enum Normalizer {
    #[default]
    Identity,
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
    Sequence(Vec<Self>),
}

impl Normalizer {
    /// Normalizes text, borrowing when the form is identity or a no-op.
    fn apply<'a>(&self, text: &'a str) -> Cow<'a, str> {
        use unicode_normalization::UnicodeNormalization as _;
        match self {
            Self::Identity => Cow::Borrowed(text),
            Self::Nfc => nfc_cow(text),
            Self::Nfd => Cow::Owned(text.nfd().collect()),
            Self::Nfkc => Cow::Owned(text.nfkc().collect()),
            Self::Nfkd => Cow::Owned(text.nfkd().collect()),
            Self::Sequence(forms) => {
                let mut current = Cow::Borrowed(text);
                for form in forms {
                    current = match form.apply(&current) {
                        Cow::Borrowed(_) => current,
                        Cow::Owned(owned) => Cow::Owned(owned),
                    };
                }
                current
            }
        }
    }
}

fn nfc_cow(text: &str) -> Cow<'_, str> {
    use unicode_normalization::UnicodeNormalization as _;
    // Compare first so already-normalized text does not pay for a copy.
    if text.nfc().eq(text.chars()) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(text.nfc().collect())
}

fn parse_normalizer(value: Option<&Value>) -> Result<Normalizer, TokenizerError> {
    let Some(value) = value else {
        return Ok(Normalizer::Identity);
    };
    if value.is_null() {
        return Ok(Normalizer::Identity);
    }
    let kind = value
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    match kind {
        "Sequence" => {
            let items = value
                .get("normalizers")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    TokenizerError::UnsupportedNormalizer("Sequence without normalizers".into())
                })?;
            let forms = items
                .iter()
                .map(|item| parse_normalizer(Some(item)))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Normalizer::Sequence(forms))
        }
        "NFC" => Ok(Normalizer::Nfc),
        "NFD" => Ok(Normalizer::Nfd),
        "NFKC" => Ok(Normalizer::Nfkc),
        "NFKD" => Ok(Normalizer::Nfkd),
        // NFC is the common form; refusing the rest keeps the contract honest.
        other => Err(TokenizerError::UnsupportedNormalizer(other.to_string())),
    }
}

fn parse_merge(entry: &Value) -> Result<Option<(String, String)>, TokenizerError> {
    match entry {
        Value::String(text) => {
            if text.starts_with("#version") {
                return Ok(None);
            }
            let (left, right) = text
                .split_once(' ')
                .ok_or_else(|| TokenizerError::InvalidMerge(text.clone()))?;
            Ok(Some((left.to_string(), right.to_string())))
        }
        Value::Array(parts) if parts.len() == 2 => {
            let left = parts[0]
                .as_str()
                .ok_or_else(|| TokenizerError::InvalidMerge(entry.to_string()))?;
            let right = parts[1]
                .as_str()
                .ok_or_else(|| TokenizerError::InvalidMerge(entry.to_string()))?;
            Ok(Some((left.to_string(), right.to_string())))
        }
        _ => Err(TokenizerError::InvalidMerge(entry.to_string())),
    }
}

static BYTE_TO_CHAR: LazyLock<[char; 256]> = LazyLock::new(|| {
    // GPT-2 byte-level alphabet: printable ranges map to themselves, the rest
    // are placed above U+0100 so every byte has a distinct visible glyph.
    let mut bytes: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut codepoints: Vec<u32> = bytes.iter().map(|&byte| u32::from(byte)).collect();
    let mut extra = 0u32;
    for byte in 0..=255u8 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            codepoints.push(256 + extra);
            extra += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (&byte, &codepoint) in bytes.iter().zip(&codepoints) {
        if let Some(character) = char::from_u32(codepoint) {
            table[usize::from(byte)] = character;
        }
    }
    table
});

static CHAR_TO_BYTE: LazyLock<HashMap<char, u8>> = LazyLock::new(|| {
    BYTE_TO_CHAR
        .iter()
        .enumerate()
        .map(|(byte, &character)| (character, byte as u8))
        .collect()
});

/// Byte-level glyph for one byte.
#[must_use]
pub fn byte_to_char(byte: u8) -> char {
    BYTE_TO_CHAR[usize::from(byte)]
}

/// Inverse of [`byte_to_char`].
#[must_use]
pub fn char_to_byte(character: char) -> Option<u8> {
    CHAR_TO_BYTE.get(&character).copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn plain_tokenizer() -> Tokenizer {
        let json = json!({
            "model": {
                "type": "BPE",
                "vocab": {
                    "a": 0,
                    "b": 1,
                    "ab": 2,
                    " ": 3,
                    "c": 4
                },
                "merges": ["a b"]
            },
            "pre_tokenizer": {
                "type": "Split",
                "pattern": {"Regex": r"[a-z]+|\s+"}
            },
            "normalizer": null,
            "added_tokens": [
                {"id": 5, "content": "<|end|>", "special": true}
            ]
        });
        Tokenizer::from_json_str(&json.to_string()).unwrap()
    }

    #[test]
    fn a_bos_token_is_never_prepended() {
        // The token exists and is special, but encoding adds nothing of its own.
        let json = json!({
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
            "pre_tokenizer": null,
            "normalizer": null,
            "added_tokens": [
                {"id": 2, "content": "<|bos|>", "special": true}
            ]
        });
        let tokenizer = Tokenizer::from_json_str(&json.to_string()).unwrap();
        assert_eq!(tokenizer.encode("ab").unwrap(), vec![0, 1]);
        assert_eq!(tokenizer.encode("<|bos|>ab").unwrap(), vec![2, 0, 1]);
    }

    #[test]
    fn nfc_normalization_composes_before_splitting() {
        let json = json!({
            "model": {"type": "BPE", "vocab": {"é": 0, "e": 1}, "merges": []},
            "pre_tokenizer": null,
            "normalizer": {"type": "NFC"},
            "added_tokens": []
        });
        let tokenizer = Tokenizer::from_json_str(&json.to_string()).unwrap();
        assert_eq!(tokenizer.encode("e\u{301}").unwrap(), vec![0]);
    }

    #[test]
    fn merges_and_added_tokens_encode_decode() {
        let tokenizer = plain_tokenizer();
        assert_eq!(tokenizer.encode("abab").unwrap(), vec![2, 2]);
        let ids = tokenizer.encode("ab <|end|> ab").unwrap();
        assert_eq!(ids, vec![2, 3, 5, 3, 2]);
        assert_eq!(tokenizer.decode(&ids).unwrap(), "ab <|end|> ab");
        assert_eq!(
            tokenizer.decode_skip_special(&ids).unwrap(),
            "ab  ab",
            "special token content is dropped"
        );
        assert!(tokenizer.is_special(5));
        assert!(!tokenizer.is_special(2));
    }

    #[test]
    fn unknown_tokens_are_reported() {
        let tokenizer = plain_tokenizer();
        // "d" is not in the tiny vocabulary.
        assert!(matches!(
            tokenizer.encode("d"),
            Err(TokenizerError::UnknownToken(token)) if token == "d"
        ));
    }

    #[test]
    fn byte_level_round_trips_arbitrary_text() {
        let mut vocab = serde_json::Map::new();
        for byte in 0..=255u8 {
            vocab.insert(byte_to_char(byte).to_string(), json!(byte));
        }
        let json = json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": r"\s+|[^\s]+"}},
                    {"type": "ByteLevel"}
                ]
            },
            "decoder": {"type": "ByteLevel"}
        });
        let tokenizer = Tokenizer::from_json_str(&json.to_string()).unwrap();
        let text = "héllo ☃ — 世界";
        let ids = tokenizer.encode(text).unwrap();
        assert_ne!(ids, Vec::<u32>::new());
        assert_eq!(tokenizer.decode(&ids).unwrap(), text);
    }

    #[test]
    fn qwen_pretokenizer_with_lookahead_compiles_and_round_trips() {
        let mut vocab = serde_json::Map::new();
        for byte in 0..=255u8 {
            vocab.insert(byte_to_char(byte).to_string(), json!(byte));
        }
        let json = json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": GPT2_PATTERN}},
                    {"type": "ByteLevel", "use_regex": true}
                ]
            },
            "decoder": {"type": "ByteLevel"}
        });
        let tokenizer = Tokenizer::from_json_str(&json.to_string()).unwrap();
        let text = "Hello, world!  It's 123.\n\nNext line.";
        let ids = tokenizer.encode(text).unwrap();
        assert_eq!(tokenizer.decode(&ids).unwrap(), text);
    }

    #[test]
    fn unsupported_model_type_is_refused() {
        let json = json!({
            "model": {"type": "Unigram", "vocab": {}, "merges": []}
        });
        assert!(matches!(
            Tokenizer::from_json_str(&json.to_string()),
            Err(TokenizerError::UnsupportedModel(kind)) if kind == "Unigram"
        ));
    }

    #[test]
    fn byte_level_alphabet_is_a_bijection() {
        let mut seen = HashSet::new();
        for byte in 0..=255u8 {
            let character = byte_to_char(byte);
            assert_eq!(char_to_byte(character), Some(byte));
            assert!(seen.insert(character));
        }
        assert_eq!(seen.len(), 256);
    }
}
