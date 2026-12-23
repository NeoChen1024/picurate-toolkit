//! Full EmbeddingGemma 2 model: text backbone plus vision and USM Conformer audio towers.

use crate::embeddinggemma2::EmbeddingGemma2TextModel;
use crate::embeddinggemma2_audio::EmbeddingGemma2AudioModel;
use crate::embeddinggemma2_vision::EmbeddingGemma2VisionModel;
use crate::error::{Error, Result};
use crate::model_dir::ModelDir;

#[derive(Clone)]
pub struct EmbeddingGemma2Model {
    pub text: EmbeddingGemma2TextModel,
    pub vision: EmbeddingGemma2VisionModel,
    pub audio: EmbeddingGemma2AudioModel,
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
        let hidden = text.config().hidden_size;
        let vision = EmbeddingGemma2VisionModel::from_dir(dir, hidden)?;
        let audio = EmbeddingGemma2AudioModel::from_dir(dir, hidden)?;
        Ok(Self {
            text,
            vision,
            audio,
        })
    }
}
