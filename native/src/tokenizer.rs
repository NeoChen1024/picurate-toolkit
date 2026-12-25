use crate::error::{Error, Result};
use crate::model_dir::ModelDir;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use tokenizers::Tokenizer;

fn tokenizer_from_dir(dir: &ModelDir) -> Result<Tokenizer> {
    let path = dir.tokenizer_path();
    let mut tokenizer = Tokenizer::from_file(&path)
        .map_err(|error| Error::new(format!("load {}: {error}", path.display())))?;
    tokenizer
        .with_truncation(None)
        .map_err(|error| Error::new(format!("disable tokenizer truncation: {error}")))?;
    tokenizer.with_padding(None);
    Ok(tokenizer)
}

/// Upper bound on the UTF-8 bytes of input text that one vocabulary token can cover.
///
/// A vocabulary key is never shorter than the input it stands for: the key of one ASCII space is
/// the 3-byte `▁`, and a byte-fallback key such as `<0xE2>` stands for one byte.
fn max_vocab_token_bytes<'a>(keys: impl Iterator<Item = &'a String>) -> usize {
    keys.map(|tok| tok.len()).max().unwrap_or(64).max(16)
}

/// The parts of `tokenizer.json` that decide whether a text can be cut at a proven position.
#[derive(Deserialize)]
struct PipelineJson {
    normalizer: Option<serde_json::Value>,
    pre_tokenizer: Option<serde_json::Value>,
    #[serde(default)]
    added_tokens: Vec<AddedTokenJson>,
    model: ModelJson,
}

#[derive(Deserialize)]
struct AddedTokenJson {
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
}

#[derive(Deserialize)]
struct ModelJson {
    #[serde(rename = "type")]
    kind: Option<String>,
    dropout: Option<f64>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    #[serde(default)]
    ignore_merges: bool,
}

/// The positions of a lowercased text where the text can be cut without a change to the tokens
/// before the cut.
///
/// A position between the characters `a` and `b` is such a position if these three conditions are
/// true:
///
/// - No vocabulary key and no added token contains `a` directly before `b`. A BPE merge makes a
///   vocabulary key that is the concatenation of its two parts, so no merge and no added-token
///   match can cover the position.
/// - `a` and `b` are vocabulary keys by themselves, so neither of them is part of a run of
///   unknown characters, which the model can fuse into one token.
/// - The tokenizer has no step that looks across the position. The table exists only for the
///   pipeline for which this is known: no normalizer or the replacement of the space by `▁`, no
///   pre-tokenizer, a BPE model without dropout, word affixes and `ignore_merges`, and added
///   tokens without `single_word`, `lstrip` and `rstrip`.
///
/// The merges on the two sides of such a position then never depend on each other, and the
/// tokens of the whole text start with the tokens of the text before the position.
struct SafeCuts {
    joined: HashSet<(char, char)>,
    single: HashSet<char>,
    space_is_metaspace: bool,
}

impl SafeCuts {
    const METASPACE: char = '▁';

    /// `model_vocab` has the keys of the BPE model. `all_keys` has these keys and the added tokens.
    fn from_tokenizer_json(
        path: &Path,
        model_vocab: &HashMap<String, u32>,
        all_keys: &HashMap<String, u32>,
    ) -> Option<Self> {
        let json: PipelineJson = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        let space_is_metaspace = match &json.normalizer {
            None => false,
            Some(normalizer) => {
                let replace_space = serde_json::json!({
                    "type": "Replace",
                    "pattern": {"String": " "},
                    "content": "▁",
                });
                if *normalizer != replace_space {
                    return None;
                }
                true
            }
        };
        let model = &json.model;
        let proven = json.pre_tokenizer.is_none()
            && model.kind.as_deref() == Some("BPE")
            && model.dropout.is_none()
            && model
                .continuing_subword_prefix
                .as_deref()
                .is_none_or(str::is_empty)
            && model
                .end_of_word_suffix
                .as_deref()
                .is_none_or(str::is_empty)
            && !model.ignore_merges
            && json
                .added_tokens
                .iter()
                .all(|token| !token.single_word && !token.lstrip && !token.rstrip);
        if !proven {
            return None;
        }
        let single = model_vocab
            .keys()
            .filter_map(|key| {
                let mut chars = key.chars();
                let first = chars.next()?;
                chars.next().is_none().then_some(first)
            })
            .collect();
        // An added token can be matched before or after the normalizer, so its pairs count in
        // both forms.
        let mut joined = HashSet::new();
        for key in all_keys.keys() {
            let mut chars = key.chars();
            let Some(mut prev) = chars.next() else {
                continue;
            };
            for next in chars {
                joined.insert((prev, next));
                if space_is_metaspace && (prev == ' ' || next == ' ') {
                    let map = |c: char| if c == ' ' { Self::METASPACE } else { c };
                    joined.insert((map(prev), map(next)));
                }
                prev = next;
            }
        }
        Some(Self {
            joined,
            single,
            space_is_metaspace,
        })
    }

    /// The last position inside `lowered`, as a byte index, at which the text can be cut.
    fn last_cut(&self, lowered: &str) -> Option<usize> {
        let normalize = |c: char| {
            if self.space_is_metaspace && c == ' ' {
                Self::METASPACE
            } else {
                c
            }
        };
        let mut chars = lowered.char_indices().rev();
        let (mut index, mut after) = chars.next().map(|(i, c)| (i, normalize(c)))?;
        for (before_index, before) in chars {
            let before = normalize(before);
            if self.single.contains(&before)
                && self.single.contains(&after)
                && !self.joined.contains(&(before, after))
            {
                return Some(index);
            }
            index = before_index;
            after = before;
        }
        None
    }
}

/// True if the lowercase form of a capital sigma does not depend on `c` but on the character
/// behind `c`. The standard library has this character class only inside `str::to_lowercase`.
fn sigma_looks_past(c: char) -> bool {
    let before_letter = format!("aΣ{c}a").to_lowercase();
    let before_space = format!("aΣ{c} ").to_lowercase();
    before_letter.chars().nth(1) != before_space.chars().nth(1)
}

/// Lowercase the first `want` bytes of `text`, or a little more. The result is a prefix of the
/// lowercase form of the whole text. The flag is true if the result is the whole text.
///
/// `str::to_lowercase` maps each character by itself, with one exception: a capital sigma becomes
/// `ς` or `σ` by the characters that follow it. The prefix therefore grows until the form of its
/// last capital sigma is decided inside the prefix.
fn lowercase_prefix(text: &str, want: usize) -> (String, bool) {
    if want >= text.len() {
        return (text.to_lowercase(), true);
    }
    let mut end = text.floor_char_boundary(want);
    // The form of the last capital sigma is open while only characters that the rule looks past
    // follow it. A capital sigma that ends the wait for an earlier one is open itself.
    let mut open = text[..end].rfind('Σ').is_some_and(|sigma| {
        text[sigma + 'Σ'.len_utf8()..end]
            .chars()
            .all(sigma_looks_past)
    });
    let mut rest = text[end..].chars();
    while open && let Some(c) = rest.next() {
        end += c.len_utf8();
        open = c == 'Σ' || sigma_looks_past(c);
    }
    (text[..end].to_lowercase(), end == text.len())
}

/// The fixed cut starts at this many times the bytes that `context - 1` tokens can cover.
///
/// Lowercasing can shrink a text to one third of its bytes, so three times these bytes still
/// hold `context - 1` tokens. The fourth part is the distance to the end of the cut text.
const SIGLIP_FIXED_CUT_FACTOR: usize = 4;

/// SigLIP2 NaFlex text tokenizer: lowercase, encode without special tokens, truncate to
/// `context - 1`, append `<eos>`, pad with `<pad>` to `context`.
///
/// The model reads only the first `context - 1` tokens, and the cost of the tokenizer grows with
/// the text, in time and in memory. The tokenizer therefore reads only the start of a long text:
///
/// - It cuts the text at a position from `SafeCuts` behind the first `context - 1` tokens. The
///   tokens are then the tokens of the whole text. Text in a natural language has such a position
///   every few characters.
/// - If the first bytes of a text have no such position, the tokenizer cuts the text at a fixed
///   length that leaves at least `window_bytes` bytes behind the tokens that the model reads. No
///   proof exists that these tokens are the tokens of the whole text in every case.
pub struct Siglip2Tokenizer {
    tokenizer: Tokenizer,
    context: usize,
    eos: u32,
    pad: u32,
    /// The bytes that `context - 1` tokens can cover. The first try reads this many bytes.
    window_bytes: usize,
    safe_cuts: Option<SafeCuts>,
}

impl Siglip2Tokenizer {
    pub fn from_dir(dir: &ModelDir, context: usize) -> Result<Self> {
        if context == 0 {
            return Err(Error::new("tokenizer context must be positive"));
        }
        let tokenizer = tokenizer_from_dir(dir)?;
        let eos = tokenizer
            .token_to_id("<eos>")
            .ok_or_else(|| Error::new("tokenizer is missing <eos>"))?;
        let pad = tokenizer
            .token_to_id("<pad>")
            .ok_or_else(|| Error::new("tokenizer is missing <pad>"))?;
        let all_keys = tokenizer.get_vocab(true);
        let window_bytes = (context - 1)
            .saturating_mul(max_vocab_token_bytes(all_keys.keys()))
            .max(1);
        let safe_cuts = SafeCuts::from_tokenizer_json(
            &dir.tokenizer_path(),
            &tokenizer.get_vocab(false),
            &all_keys,
        );
        Ok(Self {
            tokenizer,
            context,
            eos,
            pad,
            window_bytes,
            safe_cuts,
        })
    }

    pub fn context(&self) -> usize {
        self.context
    }

    fn encode(&self, lowered: &str) -> Result<tokenizers::Encoding> {
        self.tokenizer
            .encode(lowered, false)
            .map_err(|error| Error::invalid_input(format!("tokenizer encode failed: {error}")))
    }

    /// The first `context - 1` token IDs of `text`, or all of them if the text has fewer.
    fn leading_ids(&self, text: &str) -> Result<Vec<u32>> {
        let keep = self.context - 1;
        let fixed_cut_bytes = self.window_bytes.saturating_mul(SIGLIP_FIXED_CUT_FACTOR);
        let mut want = self.window_bytes;
        loop {
            let (lowered, whole) = lowercase_prefix(text, want);
            if whole {
                let mut ids = self.encode(&lowered)?.get_ids().to_vec();
                ids.truncate(keep);
                return Ok(ids);
            }
            let safe_cut = self
                .safe_cuts
                .as_ref()
                .and_then(|cuts| cuts.last_cut(&lowered));
            if let Some(cut) = safe_cut {
                let encoding = self.encode(&lowered[..cut])?;
                if let Some(ids) = encoding.get_ids().get(..keep) {
                    return Ok(ids.to_vec());
                }
            }
            if want >= fixed_cut_bytes {
                let encoding = self.encode(&lowered)?;
                let kept_end = match keep.checked_sub(1) {
                    Some(last) => encoding.get_offsets().get(last).map(|offsets| offsets.1),
                    None => Some(0),
                };
                if kept_end
                    .is_some_and(|end| end.saturating_add(self.window_bytes) <= lowered.len())
                {
                    return Ok(encoding.get_ids()[..keep].to_vec());
                }
            }
            want = want.saturating_mul(2);
        }
    }

    pub fn encode_batch(&self, texts: &[String]) -> Result<Vec<u32>> {
        let mut flat = Vec::with_capacity(texts.len() * self.context);
        for text in texts {
            let ids = self.leading_ids(text)?;
            let row_start = flat.len();
            flat.extend_from_slice(&ids);
            flat.push(self.eos);
            flat.resize(row_start + self.context, self.pad);
        }
        Ok(flat)
    }
}

/// A right-padded EmbeddingGemma 2 text batch with its 0/1 attention mask.
pub struct GemmaTokenBatch {
    pub input_ids: Vec<u32>,
    pub attention_mask: Vec<u8>,
    pub batch: usize,
    pub seq_len: usize,
    pub token_count: usize,
}

/// A varlen-packed EmbeddingGemma 2 batch: concatenated token IDs and sequence offsets `[0, len_0, ...]`.
pub struct PackedGemmaTokenBatch {
    pub input_ids: Vec<u32>,
    pub cu_seqlens: Vec<usize>,
    pub batch: usize,
    pub max_seq_len: usize,
    pub token_count: usize,
}

/// EmbeddingGemma 2 tokenizer.
pub struct EmbeddingGemma2Tokenizer {
    tokenizer: Tokenizer,
    pad: u32,
    image_token_id: u32,
    boi_id: u32,
    eoi_id: u32,
    audio_token_id: u32,
    boa_id: u32,
    eoa_id: u32,
    max_token_bytes: usize,
}

impl EmbeddingGemma2Tokenizer {
    pub fn from_dir(dir: &ModelDir) -> Result<Self> {
        let tokenizer = tokenizer_from_dir(dir)?;
        let pad = tokenizer
            .token_to_id("<pad>")
            .ok_or_else(|| Error::new("tokenizer is missing <pad>"))?;
        let image_token_id = tokenizer
            .token_to_id("<|image|>")
            .ok_or_else(|| Error::new("tokenizer is missing <|image|>"))?;
        let boi_id = tokenizer
            .token_to_id("<|image>")
            .ok_or_else(|| Error::new("tokenizer is missing <|image>"))?;
        let eoi_id = tokenizer
            .token_to_id("<image|>")
            .ok_or_else(|| Error::new("tokenizer is missing <image|>"))?;
        let audio_token_id = tokenizer
            .token_to_id("<|audio|>")
            .ok_or_else(|| Error::new("tokenizer is missing <|audio|>"))?;
        let boa_id = tokenizer
            .token_to_id("<|audio>")
            .ok_or_else(|| Error::new("tokenizer is missing <|audio>"))?;
        let eoa_id = tokenizer
            .token_to_id("<audio|>")
            .ok_or_else(|| Error::new("tokenizer is missing <audio|>"))?;
        let max_token_bytes = max_vocab_token_bytes(tokenizer.get_vocab(true).keys());
        Ok(Self {
            tokenizer,
            pad,
            image_token_id,
            boi_id,
            eoi_id,
            audio_token_id,
            boa_id,
            eoa_id,
            max_token_bytes,
        })
    }

    pub fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    pub fn boi_id(&self) -> u32 {
        self.boi_id
    }

    pub fn eoi_id(&self) -> u32 {
        self.eoi_id
    }

    pub fn audio_token_id(&self) -> u32 {
        self.audio_token_id
    }

    pub fn boa_id(&self) -> u32 {
        self.boa_id
    }

    pub fn eoa_id(&self) -> u32 {
        self.eoa_id
    }

    pub fn pad_id(&self) -> u32 {
        self.pad
    }

    /// Strict upper bound on UTF-8 byte length of a string that can fit within `max_tokens` tokens.
    pub fn max_input_bytes_for_tokens(&self, max_tokens: usize) -> usize {
        max_tokens.saturating_mul(self.max_token_bytes)
    }

    pub fn contains_media_placeholders(&self, ids: &[u32]) -> bool {
        ids.iter()
            .any(|&id| id == self.image_token_id || id == self.audio_token_id)
    }

    pub fn encode_text_ids(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|error| Error::invalid_input(format!("tokenizer encode failed: {error}")))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn encode_batch(&self, texts: &[String]) -> Result<GemmaTokenBatch> {
        if texts.is_empty() {
            return Err(Error::invalid_input("tokenizer input batch is empty"));
        }
        let mut rows = Vec::with_capacity(texts.len());
        for text in texts {
            rows.push(self.encode_text_ids(text)?);
        }
        let seq_len = rows.iter().map(Vec::len).max().unwrap_or(0);
        if seq_len == 0 {
            return Err(Error::invalid_input("tokenizer produced an empty sequence"));
        }
        let mut input_ids = Vec::with_capacity(rows.len() * seq_len);
        let mut attention_mask = Vec::with_capacity(rows.len() * seq_len);
        let mut token_count = 0usize;
        for row in &rows {
            token_count += row.len();
            let row_start = input_ids.len();
            input_ids.extend_from_slice(row);
            input_ids.resize(row_start + seq_len, self.pad);
            attention_mask.extend(std::iter::repeat_n(1u8, row.len()));
            attention_mask.resize(row_start + seq_len, 0);
        }
        Ok(GemmaTokenBatch {
            input_ids,
            attention_mask,
            batch: rows.len(),
            seq_len,
            token_count,
        })
    }

    pub fn encode_batch_packed(&self, texts: &[String]) -> Result<PackedGemmaTokenBatch> {
        if texts.is_empty() {
            return Err(Error::invalid_input("tokenizer input batch is empty"));
        }
        let mut input_ids = Vec::new();
        let mut cu_seqlens = Vec::with_capacity(texts.len() + 1);
        cu_seqlens.push(0);
        let mut max_seq_len = 0usize;
        for text in texts {
            let ids = self.encode_text_ids(text)?;
            if ids.is_empty() {
                return Err(Error::invalid_input("tokenizer produced an empty sequence"));
            }
            max_seq_len = max_seq_len.max(ids.len());
            input_ids.extend_from_slice(&ids);
            cu_seqlens.push(input_ids.len());
        }
        let token_count = input_ids.len();
        Ok(PackedGemmaTokenBatch {
            input_ids,
            cu_seqlens,
            batch: texts.len(),
            max_seq_len,
            token_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::lowercase_prefix;

    #[test]
    fn lowercase_prefix_is_a_prefix_of_the_lowercase_text() {
        // A capital sigma lowers by what follows it, and `'`, `.` and the combining acute accent
        // are looked past. `İ` grows and the Kelvin sign shrinks when they are lowercased.
        let alphabet = [
            'Σ', '\'', '\u{301}', 'a', 'A', ' ', 'İ', '\u{212A}', '.', '1',
        ];
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = |bound: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % bound
        };
        let mut grown = 0usize;
        for _ in 0..20_000 {
            let text: String = (0..next(14))
                .map(|_| alphabet[next(alphabet.len())])
                .collect();
            let full = text.to_lowercase();
            for want in 0..=text.len() {
                let (lowered, whole) = lowercase_prefix(&text, want);
                assert!(full.starts_with(&lowered), "{text:?} cut at {want}");
                assert_eq!(whole, lowered == full, "{text:?} cut at {want}");
                if !whole && lowered != text[..text.floor_char_boundary(want)].to_lowercase() {
                    grown += 1;
                }
            }
        }
        // The cases where the prefix had to grow are in the sample.
        assert!(grown > 1000, "grown={grown}");
    }
}
