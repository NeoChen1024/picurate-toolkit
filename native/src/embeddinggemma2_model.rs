//! Full EmbeddingGemma 2 model: text tower plus vision tower and multimodal projector.

use crate::blob::Blob;
use crate::embeddinggemma2::EmbeddingGemma2TextModel;
use crate::embeddinggemma2_vision::EmbeddingGemma2VisionModel;
use crate::error::{Error, Result};

pub struct EmbeddingGemma2Model<'a> {
    pub text: EmbeddingGemma2TextModel<'a>,
    pub vision: EmbeddingGemma2VisionModel<'a>,
}

impl<'a> EmbeddingGemma2Model<'a> {
    pub fn from_blob(blob: &'a Blob) -> Result<Self> {
        let metadata = blob.metadata();
        if metadata.model != "embeddinggemma2" {
            return Err(Error::new(format!(
                "blob model {:?} is not a full embeddinggemma2 model",
                metadata.model
            )));
        }
        let text = EmbeddingGemma2TextModel::from_blob(blob)?;
        let vision = EmbeddingGemma2VisionModel::from_blob(blob, text.config().hidden_size)?;
        Ok(Self { text, vision })
    }
}
