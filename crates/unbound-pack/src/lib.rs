pub mod gguf_lora;
pub mod ninfer_patch;
pub mod overlay;
pub mod pipeline;

pub use gguf_lora::{
    GGUF_DEFAULT_ALIGNMENT, GGUF_LORA_FORMAT_V1, GGUF_LORA_KIND_V1, GgufAttnKind, GgufLoraDtype,
    GgufLoraLayer, GgufMlpKind, infer_gguf_architecture, inspect_gguf_lora_file, is_gguf_file,
    write_gguf_lora_overlay,
};

pub use ninfer_patch::{
    DeltaApplyReport, DeltaBuildReport, DeltaEntry, NinferCodecVerifyReport, NinferV3Container,
    apply_ninfer_delta, build_ninfer_delta, encode_edited_tensor_for_ninfer,
    encode_fp8_row_maxabs, encode_nvfp4_batched_maxabs, revert_ninfer_delta,
    verify_ninfer_codecs_against_checkpoint, write_ninfer_delta_file,
};
pub use overlay::{
    DenseLoraTarget, KbCartridgeChunk, KbCartridgeManifest, KbCartridgeOptions, LoraActivation,
    LoraDtype, LoraLayerOverlay, LoraWriteOptions, OVERLAY_FORMAT_V1, OverlayExportReport,
    OverlayHeaderMeta, OverlayKind, PLE_NF4_ROW_BYTES, PleEngramRow, RoutedMoeLoraTarget,
    SubspaceLayerOverlay, inspect_overlay_file, write_kb_cartridge_overlay, write_lora_overlay,
    write_lora_overlay_with_options, write_ple_engram_overlay, write_ple_engram_overlay_from_json,
    write_subspace_overlay,
};
pub use pipeline::{
    PackError, PackPlan, PackStep, PackTarget, Result, build_pack_plan,
    generate_on_policy_calibration_corpus, render_model_card,
};
