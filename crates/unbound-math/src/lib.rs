pub mod ara;
pub mod error;
pub mod hc;
pub mod subspace;
pub mod surgery;

pub use ara::{AraConfig, AraResult, solve_ara_2d};
pub use error::{MathError, Result};
pub use hc::{HyperConnectionWeights, load_layer_hc_weights};
pub use subspace::{
    ContrastiveSubspace, extract_contrastive_subspace, extract_principal_subspace,
    merge_multi_axis_subspaces, subspace_principal_cosines, winsorize_rows,
};
pub use surgery::{
    DenseLoraFactors, ExpertSelectionStats, LexotomyReport, RoutedExpertLoraFactors,
    apply_guarded_lexotomy, compute_subspace_lora_factors_2d,
    compute_subspace_lora_factors_experts_3d, is_protected_token_text,
    orthogonalize_fused_experts_3d, orthogonalize_fused_experts_3d_selective,
    orthogonalize_matrix_2d,
};
