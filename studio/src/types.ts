export type OverlayKind =
  | 'kb_cartridge_v1'
  | 'subspace_v1'
  | 'lora_v1'
  | 'ple_engram_v1'
  | string;

export interface MountedOverlay {
  id: string;
  kind: OverlayKind;
  path?: string;
  file_bytes?: number;
  vram_bytes?: number;
  chunk_count?: number;
  layer_count?: number;
  max_rank?: number;
  row_count?: number;
  slot?: number;
  active_requests?: number;
  default_scale?: number;
  sha256?: string;
  base_artifact_id?: string;
  has_routed_expert_mask?: boolean;
  has_row_norm_scales?: boolean;
  name?: string;
  [key: string]: unknown;
}

export interface DefaultOverlayBinding {
  id: string;
  scale: number;
}

export interface AdminOverlaysResponse {
  overlays?: MountedOverlay[];
  default_overlays?: DefaultOverlayBinding[];
  model_id?: string;
  base_artifact_id?: string;
  [key: string]: unknown;
}

export interface ModelEntry {
  id: string;
  object?: string;
  owned_by?: string;
}

export interface StudioStatus {
  online: boolean;
  ninfer_url: string;
  overlay_dir: string;
  health: Record<string, unknown>;
  models: ModelEntry[];
  admin: AdminOverlaysResponse;
  client_tools_prompt?: string;
}

export interface DiskOverlayItem {
  file_name: string;
  path: string;
  name: string;
  kind: OverlayKind;
  file_bytes: number;
  supported: boolean;
  mounted_id?: string | null;
  spec?: Record<string, unknown>;
  error?: string;
}

export interface DiskOverlaysResponse {
  overlay_dir: string;
  files: DiskOverlayItem[];
}

export interface KbChunk {
  id: number;
  title: string;
  source: string;
  text: string;
  entities: string[];
  tf?: Record<string, number>;
  doc_len?: number;
}

export interface KbCartridgeManifest {
  version: number;
  avg_doc_len: number;
  idf: Record<string, number>;
  chunks: KbChunk[];
}

export interface KbCartridgeOptions {
  top_k: number;
  max_inject_chars: number;
  min_score: number;
  min_term_hits: number;
  always_inject_if_chars_le: number;
}

export interface CompileKbConfig {
  max_chunk_chars: number;
  chunk_overlap_chars: number;
  options: KbCartridgeOptions;
}

export interface InlineDoc {
  id: string;
  name: string;
  content: string;
}

export interface KbPreviewResponse {
  num_files: number;
  num_chunks: number;
  total_chars: number;
  num_unique_terms: number;
  avg_doc_len: number;
  elapsed_ms: number;
  manifest: KbCartridgeManifest;
}

export interface SimulatedHit {
  cartridge: string;
  chunk_id: number;
  title: string;
  source: string;
  score: number;
  entity_hits: number;
  term_hits: number;
  entities: string[];
  text: string;
}

export interface KbSimulateResponse {
  effective_query: string;
  matched: boolean;
  matched_chunks: number;
  top_score: number;
  injected_chars: number;
  injected_block: string;
  hits: SimulatedHit[];
  elapsed_us: number;
}

export interface KbCompileResponse {
  ok: boolean;
  overlay_report: {
    output_path: string;
    file_bytes: number;
    sha256: string;
    num_tensors: number;
  };
  num_files: number;
  num_chunks: number;
  total_chars: number;
  num_unique_terms: number;
  elapsed_ms: number;
  mounted?: Record<string, unknown> | null;
  manifest: KbCartridgeManifest;
}

export interface InspectOverlayResponse {
  path: string;
  file_bytes: number;
  sha256?: string;
  metadata?: Record<string, string>;
  tensors?: Record<string, { dtype: string; shape: number[]; nbytes?: number }>;
  kb_manifest?: KbCartridgeManifest;
  kb_options?: KbCartridgeOptions;
}

export interface KbProbePayload {
  active_cartridges: string[];
  matched_chunks: number;
  top_score: number;
  hits: SimulatedHit[];
}

export interface ChatTurnStats {
  ttft_ms: number | null;
  elapsed_ms: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  tok_per_s?: number;
  finish_reason?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  reasoning?: string;
  images?: string[];
  kbProbe?: KbProbePayload;
  stats?: ChatTurnStats;
  streaming?: boolean;
  error?: string;
  model?: string;
}

export interface StressCaseResult {
  category: 'recall' | 'multiturn' | 'control' | string;
  client_mode: string;
  prompt: string;
  stock_reply: string;
  target_reply: string;
  target_reasoning: string;
  completion_tokens: number;
  finish_reason: string;
  elapsed_ms: number;
  tok_per_s: number;
  loop_detected: boolean;
}

export interface StressRunResponse {
  base_model: string;
  target_model: string;
  elapsed_ms: number;
  any_loop_detected: boolean;
  exact_control_matches: number;
  total_controls: number;
  results: StressCaseResult[];
}

export interface ActiveBinding {
  id: string;
  scale: number;
}

export type WorkspaceTab = 'playground' | 'studio' | 'stress';
