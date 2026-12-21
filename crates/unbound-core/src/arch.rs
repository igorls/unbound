use crate::error::{CoreError, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchitectureKind {
    Qwen4Moe,
    GenericMoe,
    GenericDense,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub architecture: ArchitectureKind,
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub ple_layer_ids: Vec<usize>,
    pub layer_types: Vec<String>,
    pub has_vision: bool,
    pub has_mtp: bool,
}

impl ModelConfig {
    pub fn from_checkpoint_dir(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let raw = std::fs::read_to_string(&cfg_path).map_err(|source| CoreError::Io {
            path: cfg_path.clone(),
            source,
        })?;
        let root: serde_json::Value =
            serde_json::from_str(&raw).map_err(|source| CoreError::Json {
                path: cfg_path.clone(),
                source,
            })?;

        let text = root.get("text_config").unwrap_or(&root);
        let root_model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let text_model_type = text
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or(&root_model_type)
            .to_string();

        let num_experts = text
            .get("num_experts")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;

        let architecture = if root_model_type.starts_with("qwen4")
            || text_model_type.starts_with("qwen4")
        {
            ArchitectureKind::Qwen4Moe
        } else if num_experts > 0 {
            ArchitectureKind::GenericMoe
        } else {
            ArchitectureKind::GenericDense
        };

        let hidden_size = text
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| CoreError::InvalidCheckpoint {
                path: cfg_path.clone(),
                message: "missing hidden_size in config.json".into(),
            })? as usize;

        let num_hidden_layers = text
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| CoreError::InvalidCheckpoint {
                path: cfg_path.clone(),
                message: "missing num_hidden_layers in config.json".into(),
            })? as usize;

        let vocab_size = text
            .get("vocab_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;

        let rms_norm_eps = text
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;

        let hc_count = text
            .get("hc_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;

        let hc_lowrank = text
            .get("hc_lowrank")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;

        let num_experts_per_tok = text
            .get("num_experts_per_tok")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;

        let moe_intermediate_size = text
            .get("moe_intermediate_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;

        let shared_expert_intermediate_size = text
            .get("shared_expert_intermediate_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;

        let ple_layer_ids = text
            .get("ple_layer_ids")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as usize))
                    .collect()
            })
            .unwrap_or_default();

        let layer_types = text
            .get("layer_types")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default();

        let has_vision = root.get("vision_config").is_some();
        let has_mtp = text.get("mtp").is_some()
            || text
                .get("mtp_num_hidden_layers")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
                > 0;

        Ok(Self {
            architecture,
            model_type: root_model_type,
            hidden_size,
            num_hidden_layers,
            vocab_size,
            rms_norm_eps,
            hc_count,
            hc_lowrank,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            ple_layer_ids,
            layer_types,
            has_vision,
            has_mtp,
        })
    }

    /// Flattened hyper-connection stream width (`hc_count * hidden_size`).
    pub fn stream_width(&self) -> usize {
        self.hc_count.max(1) * self.hidden_size
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditableComponent {
    LinearAttnOutProj,
    SelfAttnOutProj,
    SharedExpertDownProj,
    RoutedExpertsDownProj,
    DenseMlpDownProj,
    LmHead,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProtectedFamily {
    Vision,
    Mtp,
    Ple,
    SsmControl,
}

impl std::fmt::Display for ProtectedFamily {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Vision => write!(f, "vision"),
            Self::Mtp => write!(f, "mtp"),
            Self::Ple => write!(f, "ple"),
            Self::SsmControl => write!(f, "ssm_control"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HyperConnectionRole {
    AttnHyperConnection,
    MlpHyperConnection,
    FinalMixer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TensorClassification {
    Editable {
        component: EditableComponent,
        layer: Option<usize>,
    },
    Protected {
        family: ProtectedFamily,
        layer: Option<usize>,
    },
    HyperConnection {
        role: HyperConnectionRole,
        layer: Option<usize>,
    },
    Untouched {
        layer: Option<usize>,
    },
}

fn parse_layer_index(name: &str) -> Option<usize> {
    let marker = ".layers.";
    let pos = name.find(marker)?;
    let rest = &name[pos + marker.len()..];
    let end = rest.find('.')?;
    rest[..end].parse::<usize>().ok()
}

/// Classify a tensor name into editable, hard-protected, hyper-connection metadata, or untouched.
///
/// Protection rules are evaluated FIRST so Vision, MTP, PLE, and DeltaNet recurrence tensors
/// can never accidentally match an editable suffix (e.g. `mtp.layers.0.self_attn.o_proj.weight`).
pub fn classify_tensor(name: &str, _config: &ModelConfig) -> TensorClassification {
    // 1. Hard-protected families (evaluated before any layer/component rules)
    if name.starts_with("model.visual.")
        || name.starts_with("visual.")
        || name.starts_with("model.vision_tower.")
        || name.starts_with("vision_tower.")
        || name.starts_with("model.vision_adapter.")
        || name.starts_with("vision_adapter.")
        || name.starts_with("model.vision_projection.")
        || name.starts_with("vision_projection.")
        || name.starts_with("model.vision_model.")
        || name.starts_with("vision_model.")
        || name.starts_with("multi_modal_projector.")
    {
        return TensorClassification::Protected {
            family: ProtectedFamily::Vision,
            layer: None,
        };
    }
    if name.starts_with("mtp.") {
        return TensorClassification::Protected {
            family: ProtectedFamily::Mtp,
            layer: parse_layer_index(name),
        };
    }

    let layer = parse_layer_index(name);

    if name.contains(".ple.") || name.contains("per_layer_token_embd") {
        return TensorClassification::Protected {
            family: ProtectedFamily::Ple,
            layer,
        };
    }
    if name.ends_with(".linear_attn.A_log")
        || name.ends_with(".linear_attn.dt_bias")
        || name.contains(".linear_attn.conv1d.")
    {
        return TensorClassification::Protected {
            family: ProtectedFamily::SsmControl,
            layer,
        };
    }

    // 2. Hyper-connection mixer parameters (read-only for exact 2048-dim stream reconstruction)
    if name.contains(".attn_hyper_connection.") {
        return TensorClassification::HyperConnection {
            role: HyperConnectionRole::AttnHyperConnection,
            layer,
        };
    }
    if name.contains(".mlp_hyper_connection.") {
        return TensorClassification::HyperConnection {
            role: HyperConnectionRole::MlpHyperConnection,
            layer,
        };
    }
    if name.contains(".hyper_connection_mixer.") {
        return TensorClassification::HyperConnection {
            role: HyperConnectionRole::FinalMixer,
            layer: None,
        };
    }

    // 3. Editable residual-writing projections & lm_head
    if name == "lm_head.weight" {
        return TensorClassification::Editable {
            component: EditableComponent::LmHead,
            layer: None,
        };
    }

    if let Some(l) = layer {
        if name.ends_with(".linear_attn.out_proj.weight") {
            return TensorClassification::Editable {
                component: EditableComponent::LinearAttnOutProj,
                layer: Some(l),
            };
        }
        if name.ends_with(".self_attn.o_proj.weight") {
            return TensorClassification::Editable {
                component: EditableComponent::SelfAttnOutProj,
                layer: Some(l),
            };
        }
        if name.ends_with(".mlp.shared_expert.down_proj.weight")
            || name.ends_with(".mlp.shared_experts.down_proj.weight")
        {
            return TensorClassification::Editable {
                component: EditableComponent::SharedExpertDownProj,
                layer: Some(l),
            };
        }
        if name.ends_with(".mlp.experts.down_proj")
            || name.ends_with(".mlp.experts.down_proj.weight")
        {
            return TensorClassification::Editable {
                component: EditableComponent::RoutedExpertsDownProj,
                layer: Some(l),
            };
        }
        if name.ends_with(".mlp.down_proj.weight") {
            return TensorClassification::Editable {
                component: EditableComponent::DenseMlpDownProj,
                layer: Some(l),
            };
        }
    }

    TensorClassification::Untouched { layer }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen4_cfg() -> ModelConfig {
        ModelConfig {
            architecture: ArchitectureKind::Qwen4Moe,
            model_type: "qwen4_moe".into(),
            hidden_size: 2048,
            num_hidden_layers: 40,
            vocab_size: 248320,
            rms_norm_eps: 1e-6,
            hc_count: 4,
            hc_lowrank: 256,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            ple_layer_ids: vec![2],
            layer_types: vec![],
            has_vision: true,
            has_mtp: true,
        }
    }

    #[test]
    fn protects_mtp_vision_ple_and_ssm_before_editable_rules() {
        let cfg = qwen4_cfg();
        assert_eq!(
            classify_tensor("mtp.layers.0.self_attn.o_proj.weight", &cfg),
            TensorClassification::Protected {
                family: ProtectedFamily::Mtp,
                layer: Some(0)
            }
        );
        assert_eq!(
            classify_tensor("model.visual.blocks.0.attn.proj.weight", &cfg),
            TensorClassification::Protected {
                family: ProtectedFamily::Vision,
                layer: None
            }
        );
        assert_eq!(
            classify_tensor("model.language_model.layers.2.ple.ngram_embd.0.weight", &cfg),
            TensorClassification::Protected {
                family: ProtectedFamily::Ple,
                layer: Some(2)
            }
        );
        assert_eq!(
            classify_tensor("model.language_model.layers.0.linear_attn.A_log", &cfg),
            TensorClassification::Protected {
                family: ProtectedFamily::SsmControl,
                layer: Some(0)
            }
        );
    }

    #[test]
    fn classifies_qwen4_editable_and_hc_tensors() {
        let cfg = qwen4_cfg();
        assert_eq!(
            classify_tensor("model.language_model.layers.7.self_attn.o_proj.weight", &cfg),
            TensorClassification::Editable {
                component: EditableComponent::SelfAttnOutProj,
                layer: Some(7)
            }
        );
        assert_eq!(
            classify_tensor("model.language_model.layers.6.linear_attn.out_proj.weight", &cfg),
            TensorClassification::Editable {
                component: EditableComponent::LinearAttnOutProj,
                layer: Some(6)
            }
        );
        assert_eq!(
            classify_tensor("model.language_model.layers.12.mlp.experts.down_proj", &cfg),
            TensorClassification::Editable {
                component: EditableComponent::RoutedExpertsDownProj,
                layer: Some(12)
            }
        );
        assert_eq!(
            classify_tensor("model.language_model.layers.12.mlp_hyper_connection.hc_norm.weight", &cfg),
            TensorClassification::HyperConnection {
                role: HyperConnectionRole::MlpHyperConnection,
                layer: Some(12)
            }
        );
    }

    #[test]
    fn protects_muse_glimmer_vision_tower_adapter_and_projection() {
        let cfg = qwen4_cfg();
        for name in [
            "model.vision_tower.layers.0.attn.proj.weight",
            "model.vision_tower.layers.3.mlp.down_proj.weight",
            "model.vision_adapter.fc1.weight",
            "model.vision_projection.weight",
        ] {
            assert_eq!(
                classify_tensor(name, &cfg),
                TensorClassification::Protected {
                    family: ProtectedFamily::Vision,
                    layer: None
                },
                "expected Vision protection for {name}"
            );
        }
        assert_eq!(
            classify_tensor("model.language_model.layers.20.mlp.down_proj.weight", &cfg),
            TensorClassification::Editable {
                component: EditableComponent::DenseMlpDownProj,
                layer: Some(20)
            }
        );
    }
}
