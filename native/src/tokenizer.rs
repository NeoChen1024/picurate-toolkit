use crate::error::{Error, Result};
use crate::model_dir::ModelDir;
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

/// SigLIP2 NaFlex text tokenizer: lowercase, encode without special tokens, truncate to `context - 1`,
/// append `<eos>`, pad with `<pad>` to `context`.
pub struct Siglip2Tokenizer {
    tokenizer: Tokenizer,
    context: usize,
    eos: u32,
    pad: u32,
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
        Ok(Self {
            tokenizer,
            context,
            eos,
            pad,
        })
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn encode_batch(&self, texts: &[String]) -> Result<Vec<u32>> {
        let mut flat = Vec::with_capacity(texts.len() * self.context);
        for text in texts {
            let lowered = text.to_lowercase();
            let encoding = self
                .tokenizer
                .encode(lowered.as_str(), false)
                .map_err(|error| {
                    Error::invalid_input(format!("tokenizer encode failed: {error}"))
                })?;
            let ids = encoding.get_ids();
            let take = ids.len().min(self.context - 1);
            let row_start = flat.len();
            flat.extend_from_slice(&ids[..take]);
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
        // Upper bound on UTF-8 bytes represented by one vocabulary token (SentencePiece `▁` is 3 bytes
        // in vocab keys for 1 ASCII space, so `tok.len()` is a strict upper bound on input UTF-8 bytes).
        let max_token_bytes = tokenizer
            .get_vocab(true)
            .keys()
            .map(|tok| tok.len())
            .max()
            .unwrap_or(64)
            .max(16);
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
