//! Model loading, NUMA replica allocation, and startup summary logging.

use super::config::{ModelKind, ServerConfig};
use crate::embeddinggemma2::EmbeddingGemma2TextModel;
use crate::embeddinggemma2_model::EmbeddingGemma2Model;
use crate::error::{Error, Result};
use crate::model_dir::ModelDir;
use crate::runtime::WorkerGroup;
use crate::siglip2::Siglip2TextModel;
use crate::siglip2_image::Siglip2Model;
use crate::tagger::PixaiTaggerModel;
use crate::tagger_caption::TaggerVocabulary;
use crate::tokenizer::{EmbeddingGemma2Tokenizer, Siglip2Tokenizer};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;
use tracing::info;

pub(super) struct LoadedGemma {
    pub(super) dir: ModelDir,
    pub(super) tokenizer: EmbeddingGemma2Tokenizer,
    pub(super) text: EmbeddingGemma2TextModel,
    pub(super) full: Option<EmbeddingGemma2Model>,
}

pub(super) struct LoadedSiglip {
    pub(super) dir: ModelDir,
    pub(super) tokenizer: Siglip2Tokenizer,
    pub(super) text: Siglip2TextModel,
    pub(super) full: Option<Siglip2Model>,
}

pub(super) struct LoadedTagger {
    pub(super) dir: ModelDir,
    pub(super) model: PixaiTaggerModel,
    pub(super) tag_names: Vec<String>,
    pub(super) tag_categories: Vec<String>,
    pub(super) rating_indices: Vec<usize>,
    pub(super) vocab: TaggerVocabulary,
    pub(super) vocab_json: Value,
}

impl LoadedTagger {
    pub(super) fn effective_precision(&self) -> &str {
        if self.dir.is_w8a8_quantized() {
            "w8a8"
        } else {
            self.dir.metadata().precision.as_str()
        }
    }
}

pub(super) struct ModelSet {
    pub(super) gemma: Option<LoadedGemma>,
    pub(super) siglip: Option<LoadedSiglip>,
    pub(super) tagger: Option<LoadedTagger>,
    pub(super) siglip_seq_len: usize,
}

impl ModelSet {
    pub(super) fn loaded_model_kinds(&self) -> Vec<ModelKind> {
        let mut out = Vec::with_capacity(3);
        if self.gemma.is_some() {
            out.push(ModelKind::EmbeddingGemma2);
        }
        if self.siglip.is_some() {
            out.push(ModelKind::Siglip2);
        }
        if self.tagger.is_some() {
            out.push(ModelKind::PixaiTagger);
        }
        out
    }

    pub(super) fn loaded_model_ids(&self) -> Vec<&'static str> {
        self.loaded_model_kinds()
            .into_iter()
            .map(ModelKind::id)
            .collect()
    }

    pub(super) fn loaded_embedding_model_ids(&self) -> Vec<&'static str> {
        let mut out = Vec::with_capacity(2);
        if self.gemma.is_some() {
            out.push(ModelKind::EmbeddingGemma2.id());
        }
        if self.siglip.is_some() {
            out.push(ModelKind::Siglip2.id());
        }
        out
    }

    pub(super) fn startup_summaries(&self, siglip_seq_len: usize) -> (String, String, String) {
        let gemma_summary = match &self.gemma {
            Some(g) => {
                let prec = g.dir.metadata().precision.as_str();
                let modes = if g.full.is_some() {
                    "text+image+audio"
                } else {
                    "text"
                };
                format!("{prec}({modes})")
            }
            None => "disabled".to_owned(),
        };
        let siglip_summary = match &self.siglip {
            Some(s) => {
                let prec = s.dir.metadata().precision.as_str();
                let modes = if s.full.is_some() {
                    "text+image"
                } else {
                    "text"
                };
                format!("{prec}({modes},seq={siglip_seq_len})")
            }
            None => "disabled".to_owned(),
        };
        let tagger_summary = match &self.tagger {
            Some(t) => format!(
                "{}(image,{})",
                t.effective_precision(),
                t.model.config().img_size
            ),
            None => "disabled".to_owned(),
        };
        (gemma_summary, siglip_summary, tagger_summary)
    }

    pub(super) fn log_ready_events(&self, siglip_seq_len: usize) {
        if let Some(g) = &self.gemma {
            let modes = if g.full.is_some() {
                "text+image+audio"
            } else {
                "text"
            };
            info!(
                event = "model_ready",
                openai_model = "embeddinggemma-2",
                endpoint = "/v1/embeddings",
                precision = g.dir.metadata().precision.as_str(),
                modalities = modes,
                dimensions = "128,256,512,768",
                context_length = g.text.config().max_length,
            );
        }
        if let Some(s) = &self.siglip {
            let modes = if s.full.is_some() {
                "text+image"
            } else {
                "text"
            };
            info!(
                event = "model_ready",
                openai_model = "siglip2-so400m-patch16-naflex",
                endpoint = "/v1/embeddings",
                precision = s.dir.metadata().precision.as_str(),
                modalities = modes,
                dimensions = 1152usize,
                patch_budget = siglip_seq_len,
            );
        }
        if let Some(t) = &self.tagger {
            info!(
                event = "model_ready",
                openai_model = "pixai-tagger-v1.0",
                endpoint = "/v1/tag",
                precision = t.effective_precision(),
                modalities = "image",
                image_size = t.model.config().img_size,
                num_classes = t.model.config().num_classes,
            );
        }
    }
}

pub(super) fn load_models(config: &ServerConfig) -> Result<ModelSet> {
    if config.embeddinggemma_dir.is_none()
        && config.siglip2_dir.is_none()
        && config.tagger_dir.is_none()
    {
        return Err(Error::new(
            "serve requires at least one of --embeddinggemma-dir, --siglip2-dir, or --tagger-dir",
        ));
    }
    if config.siglip2_dir.is_some() && config.siglip_seq_len == 0 {
        return Err(Error::new("SigLIP2 patch budget must be positive"));
    }

    let gemma = match &config.embeddinggemma_dir {
        Some(dir_path) => {
            let dir = ModelDir::load_ram(dir_path)?;
            let is_full = match dir.metadata().model.as_str() {
                "embeddinggemma2_text" => false,
                "embeddinggemma2" => true,
                other => {
                    return Err(Error::new(format!(
                        "{} is not an EmbeddingGemma 2 model directory (model {other:?})",
                        dir_path.display()
                    )));
                }
            };
            let full = if is_full {
                Some(EmbeddingGemma2Model::from_dir(&dir)?)
            } else {
                None
            };
            let text = match &full {
                Some(m) => m.text.clone(),
                None => EmbeddingGemma2TextModel::from_dir(&dir)?,
            };
            let tokenizer = EmbeddingGemma2Tokenizer::from_dir(&dir)?;
            Some(LoadedGemma {
                dir,
                tokenizer,
                text,
                full,
            })
        }
        None => None,
    };

    let siglip = match &config.siglip2_dir {
        Some(dir_path) => {
            let dir = ModelDir::load_ram(dir_path)?;
            let is_full = match dir.metadata().model.as_str() {
                "siglip2_text" => false,
                "siglip2" => true,
                other => {
                    return Err(Error::new(format!(
                        "{} is not a SigLIP2 model directory (model {other:?})",
                        dir_path.display()
                    )));
                }
            };
            let full = if is_full {
                Some(Siglip2Model::from_dir(&dir)?)
            } else {
                None
            };
            let text = match &full {
                Some(m) => m.text.clone(),
                None => Siglip2TextModel::from_dir(&dir)?,
            };
            let tokenizer =
                Siglip2Tokenizer::from_dir(&dir, text.config().max_position_embeddings)?;
            Some(LoadedSiglip {
                dir,
                tokenizer,
                text,
                full,
            })
        }
        None => None,
    };

    let tagger = match &config.tagger_dir {
        Some(dir_path) => {
            let dir = ModelDir::load_ram(dir_path)?;
            if dir.metadata().model != "pixai_tagger" {
                return Err(Error::new(format!(
                    "{} is not a PixAI tagger model directory (model {:?})",
                    dir_path.display(),
                    dir.metadata().model
                )));
            }
            let model = PixaiTaggerModel::from_dir(&dir)?;
            let num_classes = model.config().num_classes;
            let extra = &dir.metadata().extra;
            let tag_names: Vec<String> = extra
                .get("tags")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::new("pixai_tagger config.json extra is missing `tags`"))?
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| Error::new("pixai_tagger `tags` entries must be strings"))
                })
                .collect::<Result<Vec<_>>>()?;
            if tag_names.len() != num_classes {
                return Err(Error::new(format!(
                    "pixai_tagger tags length {} != num_classes {num_classes}",
                    tag_names.len()
                )));
            }
            let mut tag_categories = vec![String::new(); num_classes];
            let mut rating_indices = Vec::new();
            let mut offset = 0usize;
            let split = extra
                .get("tags_split")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    Error::new("pixai_tagger config.json extra is missing `tags_split`")
                })?;
            for entry in split {
                let pair = entry.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
                    Error::new("pixai_tagger `tags_split` entry must be [name, count]")
                })?;
                let cat = pair[0]
                    .as_str()
                    .ok_or_else(|| Error::new("pixai_tagger category name must be a string"))?;
                let count = pair[1]
                    .as_u64()
                    .ok_or_else(|| Error::new("pixai_tagger category count must be an integer"))?
                    as usize;
                let norm_cat = if cat == "style" { "artist" } else { cat };
                for idx in offset..(offset + count).min(num_classes) {
                    tag_categories[idx] = norm_cat.to_owned();
                    if norm_cat == "rating" {
                        rating_indices.push(idx);
                    }
                }
                offset += count;
            }
            let meta = dir.metadata();
            let repo = meta
                .repo
                .as_deref()
                .unwrap_or("pixai-labs/pixai-tagger-v1.0");
            let rev = meta.revision.as_deref().unwrap_or("main");
            let prec = if dir.is_w8a8_quantized() {
                "w8a8"
            } else {
                meta.precision.as_str()
            };
            let vocab_json = json!({
                "model": "pixai-tagger-v1.0",
                "model_id": format!("{repo}@{rev}"),
                "precision": prec,
                "dtype_name": format!("native-{prec}"),
                "image_size": model.config().img_size,
                "num_classes": num_classes,
                "tags": extra.get("tags").cloned().unwrap_or(Value::Null),
                "tags_split": extra.get("tags_split").cloned().unwrap_or(Value::Null),
                "category_best_threshold": extra.get("category_best_threshold").cloned().unwrap_or(Value::Null),
                "tags_best_threshold": extra.get("tags_best_threshold").cloned().unwrap_or(Value::Null),
            });
            let vocab = TaggerVocabulary::from_extra(extra, num_classes)?;
            Some(LoadedTagger {
                dir,
                model,
                tag_names,
                tag_categories,
                rating_indices,
                vocab,
                vocab_json,
            })
        }
        None => None,
    };

    Ok(ModelSet {
        gemma,
        siglip,
        tagger,
        siglip_seq_len: config.siglip_seq_len,
    })
}

/// Allocate one 2 MiB THP `ModelSet` replica per distinct NUMA node, faulted on a worker
/// pinned to that NUMA node so pages bind to local DRAM channels.
pub(super) fn load_numa_replicas(
    groups: &[Arc<WorkerGroup>],
    config: &ServerConfig,
) -> Result<BTreeMap<u32, Arc<ModelSet>>> {
    let mut numa_models: BTreeMap<u32, Arc<ModelSet>> = BTreeMap::new();
    for group in groups {
        let node = group.numa_node();
        if !numa_models.contains_key(&node) {
            let loaded = group.install(|| load_models(config))?;
            numa_models.insert(node, Arc::new(loaded));
        }
    }
    Ok(numa_models)
}
