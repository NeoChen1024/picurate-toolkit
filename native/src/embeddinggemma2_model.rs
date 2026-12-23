//! Full EmbeddingGemma 2 model: text tower plus vision tower and multimodal projector.

use crate::embeddinggemma2::EmbeddingGemma2TextModel;
use crate::embeddinggemma2_vision::EmbeddingGemma2VisionModel;
use crate::error::{Error, Result};
use crate::model_dir::ModelDir;

#[derive(Clone)]
pub struct EmbeddingGemma2Model {
    pub text: EmbeddingGemma2TextModel,
    pub vision: EmbeddingGemma2VisionModel,
}

impl EmbeddingGemma2Model {
    pub fn from_dir(dir: &ModelDir) -> Result<Self> {
        let metadata = dir.metadata();
        if metadata.model != "embeddinggemma2" {
            return Err(Error::new(format!(
                "model {:?} is not a full embeddinggemma2 model",
                metadata.model
            )));
        }
        let text = EmbeddingGemma2TextModel::from_dir(dir)?;
        let vision = EmbeddingGemma2VisionModel::from_dir(dir, text.config().hidden_size)?;
        Ok(Self { text, vision })
    }
}
