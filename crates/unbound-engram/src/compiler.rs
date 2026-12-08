//! End-to-end PLE Engram Compiler orchestrating:
//! 1. Entity subword span discovery & punctuation/collision filtering via NInfer `/v1/hidden_states`,
//! 2. Stage 1 multi-prompt head-masked Layer-1 Adam warm-start (aliases + compositional facets),
//! 3. Stage 2 end-to-end `L39` `MeZO`/`SPSA` refinement via `/v1/score` + `/v1/overlays/patch-ple`,
//! 4. Direct `.ninfer-overlay` (`ple_engram_v1`) safetensors emission with bit-exact `orig_nf4_rows`.

use crate::error::{EngramError, Result};
use crate::nf4::PLE_HEAD_DIM;
use crate::optimizer::{
    NinferLivePatchBackend, NinferScoreObjective, Stage2Report, TrainablePleRow,
    optimize_ple_mezo_spsa,
};
use crate::ple_module::{MultiPromptSolveInput, Qwen4PleModule, solve_ple_multiprompt};
use crate::spec::KbSpec;
use crate::store::{PLE_EMBED_DIM, PLE_NUM_HEADS, PleTableStore};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use unbound_ninfer::HttpNinferClient;
use unbound_pack::{
    OverlayExportReport, OverlayHeaderMeta, PleEngramRow, write_ple_engram_overlay,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityCompileAudit {
    pub entity: String,
    pub span_tokens: Vec<String>,
    pub writable_slot_offsets: Vec<usize>,
    pub skipped_punctuation_tokens: Vec<String>,
    pub rows_allocated: usize,
    pub facet_cos_before: Vec<f32>,
    pub facet_cos_after: Vec<f32>,
    pub slot_norms: Vec<f32>,
    pub stage1_best_mse: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollisionAudit {
    pub global_row: u64,
    pub kept_entity: String,
    pub skipped_entity: String,
    pub token_text: String,
    pub head_idx: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileEngramReport {
    pub pack_name: String,
    pub base_artifact_id: String,
    pub num_entities: usize,
    pub num_rows: usize,
    pub collisions: Vec<CollisionAudit>,
    pub entities: Vec<EntityCompileAudit>,
    pub stage2: Option<Stage2Report>,
    pub overlay: OverlayExportReport,
}

/// Locate the contiguous token indices whose concatenated decoded texts cover `target`
/// (case-insensitive substring match, preferring the last occurrence inside the user turn).
pub fn find_token_span(token_texts: &[String], target: &str) -> Result<Vec<usize>> {
    let needle = target.trim().to_lowercase();
    if needle.is_empty() {
        return Err(EngramError::InvalidSpec("empty target span string".into()));
    }
    let mut best: Option<Vec<usize>> = None;
    let n = token_texts.len();
    for start in 0..n {
        let mut buf = String::new();
        for end in start..n.min(start + 24) {
            buf.push_str(&token_texts[end]);
            let norm = buf.trim().to_lowercase();
            if norm == needle || (norm.contains(&needle) && buf.len() <= target.len() + 6) {
                // Shrink leading non-matching tokens if any
                let mut s = start;
                while s < end {
                    let sub: String = token_texts[s + 1..=end].concat();
                    if sub.trim().to_lowercase().contains(&needle) {
                        s += 1;
                    } else {
                        break;
                    }
                }
                best = Some((s..=end).collect());
                break;
            }
            if buf.len() > target.len() + 12 {
                break;
            }
        }
    }
    best.ok_or_else(|| {
        EngramError::InvalidSpec(format!(
            "could not locate token span for '{target}' in {} tokens",
            token_texts.len()
        ))
    })
}

/// Returns true if a subword token consists solely of punctuation/whitespace (e.g. `"-"`, `"/"`, `":"`),
/// which should be skipped during PLE patching to preserve exact entity surface spelling.
pub fn is_punctuation_token(tok: &str) -> bool {
    let trimmed = tok.trim();
    trimmed.is_empty() || trimmed.chars().all(|c| !c.is_alphanumeric())
}

/// Compute the Layer-1 post-PLE residual vector `[hc_dim]` at the last token of `keyword` inside `context`.
async fn fetch_post_ple_concept_vec(
    client: &HttpNinferClient,
    store: &PleTableStore,
    ple: &Qwen4PleModule,
    system: &str,
    context: &str,
    keyword: &str,
) -> Result<Vec<f32>> {
    let seq = client
        .fetch_hidden_states_sequence(Some(system), context, &[1])
        .await?;
    let span = find_token_span(&seq.token_texts, keyword)?;
    let target_pos = *span.last().unwrap();
    let rows_per_t = store.token_rows(&seq.token_ids);
    let mut e_seq = vec![0.0f32; seq.seq_len * PLE_EMBED_DIM];
    for (t, r16) in rows_per_t.iter().enumerate() {
        let emb = store.read_token_embed_2048(r16)?;
        e_seq[t * PLE_EMBED_DIM..(t + 1) * PLE_EMBED_DIM].copy_from_slice(&emb);
    }
    let fwd = ple.forward_sequence(&e_seq, &seq.states, seq.seq_len);
    let hc = ple.hc_dim;
    let mut post = vec![0.0f32; hc];
    for i in 0..hc {
        post[i] = seq.states[target_pos * hc + i] + fwd.delta_h[target_pos * hc + i];
    }
    Ok(post)
}

/// Compile a declarative `KbSpec` into a verified `.ninfer-overlay` (`ple_engram_v1`) file.
pub async fn compile_engram(
    spec: &KbSpec,
    ninfer_path: &Path,
    base_bf16_dir: Option<&Path>,
    client: &HttpNinferClient,
    out_overlay_path: &Path,
) -> Result<CompileEngramReport> {
    spec.validate()?;
    let store = PleTableStore::open(ninfer_path)?;

    let need_ple_module = spec.stage1.enabled
        && spec
            .entities
            .iter()
            .any(|e| e.alias.is_some() || !e.facets.is_empty());

    let ple_module = if need_ple_module {
        let dir = base_bf16_dir.ok_or_else(|| {
            EngramError::InvalidSpec(
                "Stage 1 alias/facet warm-start requires --base <bf16_checkpoint_dir> for Layer-1 PLE weights".into(),
            )
        })?;
        tracing::info!("Loading Qwen4 Layer-1 PLE weights from {}", dir.display());
        Some(Qwen4PleModule::load_from_checkpoint(dir)?)
    } else {
        None
    };

    // Global deduplicated row table: global_row -> (TrainablePleRow, owner_entity)
    let mut row_map: BTreeMap<u64, TrainablePleRow> = BTreeMap::new();
    let mut row_owner: HashMap<u64, String> = HashMap::new();
    let mut collisions: Vec<CollisionAudit> = Vec::new();
    let mut entity_audits: Vec<EntityCompileAudit> = Vec::new();
    let mut entity_meta_json: Vec<serde_json::Value> = Vec::new();

    for ent in &spec.entities {
        let contexts = spec.effective_contexts(ent);
        tracing::info!(
            "Compiling entity '{}' ({} contexts, {} facets, {} qa)",
            ent.name,
            contexts.len(),
            ent.facets.len(),
            ent.qa.len()
        );

        let mut e_seqs = Vec::with_capacity(contexts.len());
        let mut h_seqs = Vec::with_capacity(contexts.len());
        let mut seq_lens = Vec::with_capacity(contexts.len());
        let mut spans: Vec<Vec<usize>> = Vec::with_capacity(contexts.len());
        let mut rows_ref: Option<Vec<[u64; PLE_NUM_HEADS]>> = None;
        let mut toks_ref: Option<Vec<String>> = None;

        for ctx in &contexts {
            let seq = client
                .fetch_hidden_states_sequence(Some(&spec.system_prompt), ctx, &[1])
                .await?;
            let span = find_token_span(&seq.token_texts, &ent.name)?;
            if let Some(first_span) = spans.first() {
                if span.len() != first_span.len() {
                    tracing::warn!(
                        "Context '{}' tokenized '{}' to {} tokens vs {}, skipping context",
                        ctx,
                        ent.name,
                        span.len(),
                        first_span.len()
                    );
                    continue;
                }
            }
            let r_per_t = store.token_rows(&seq.token_ids);
            let mut e_seq = vec![0.0f32; seq.seq_len * PLE_EMBED_DIM];
            for (t, r16) in r_per_t.iter().enumerate() {
                let emb = store.read_token_embed_2048(r16)?;
                e_seq[t * PLE_EMBED_DIM..(t + 1) * PLE_EMBED_DIM].copy_from_slice(&emb);
            }
            if rows_ref.is_none() {
                rows_ref = Some(r_per_t);
                toks_ref = Some(seq.token_texts.clone());
            }
            seq_lens.push(seq.seq_len);
            e_seqs.push(e_seq);
            h_seqs.push(seq.states);
            spans.push(span);
        }

        if spans.is_empty() {
            return Err(EngramError::InvalidSpec(format!(
                "no usable context matched entity '{}'",
                ent.name
            )));
        }

        let rows_ref = rows_ref.unwrap();
        let toks_ref = toks_ref.unwrap();
        let span0 = &spans[0];
        let span_tokens: Vec<String> = span0.iter().map(|&p| toks_ref[p].clone()).collect();

        // Candidate writable offsets: rel_off >= 1 (entity-internal bigrams/trigrams only; never rel_off == 0!)
        let mut candidate_slots = Vec::new();
        let mut skipped_punct = Vec::new();
        for rel_off in 1..span0.len() {
            let tok = &span_tokens[rel_off];
            if spec.stage1.skip_punctuation && is_punctuation_token(tok) {
                skipped_punct.push(tok.clone());
                continue;
            }
            candidate_slots.push(rel_off);
        }
        if candidate_slots.is_empty() {
            return Err(EngramError::InvalidSpec(format!(
                "entity '{}' tokenized to only {} token(s) ({:?}); PLE n-gram injection requires >= 2 subword tokens",
                ent.name,
                span_tokens.len(),
                span_tokens
            )));
        }

        // Run Stage 1 if enabled and entity has alias or facets
        let mut slot_offsets_used = Vec::new();
        let mut learned_slot_vecs: Vec<([f32; PLE_EMBED_DIM], usize)> = Vec::new();
        let mut cos_before = Vec::new();
        let mut cos_after = Vec::new();
        let mut slot_norms = Vec::new();
        let mut best_mse = None;

        if let Some(ref ple) = ple_module {
            let mut slot_rel_offsets = Vec::new();
            let mut facet_post_vecs = Vec::new();
            let mut betas = Vec::new();

            if let Some(alias) = &ent.alias {
                // Alias transplant: map every candidate slot to the alias's post-PLE concept vector
                let alias_ctx = format!("Tell me about {alias}.");
                let alias_vec = fetch_post_ple_concept_vec(
                    client,
                    &store,
                    ple,
                    &spec.system_prompt,
                    &alias_ctx,
                    alias,
                )
                .await?;
                for &rel_off in &candidate_slots {
                    slot_rel_offsets.push(rel_off);
                    facet_post_vecs.push(alias_vec.clone());
                    betas.push(spec.stage1.default_beta);
                }
            } else if !ent.facets.is_empty() {
                // Map facets across available candidate slots (respecting explicit slot_offset)
                let mut auto_cursor = 0usize;
                for facet in &ent.facets {
                    let rel_off = if let Some(explicit) = facet.slot_offset {
                        if explicit == 0 || explicit >= span0.len() {
                            return Err(EngramError::InvalidSpec(format!(
                                "facet '{}' slot_offset {} out of range 1..{}",
                                facet.keyword,
                                explicit,
                                span0.len()
                            )));
                        }
                        explicit
                    } else {
                        if auto_cursor >= candidate_slots.len() {
                            tracing::warn!(
                                "Entity '{}' has more facets ({}) than writable subword slots ({}); truncating extra facet '{}'",
                                ent.name,
                                ent.facets.len(),
                                candidate_slots.len(),
                                facet.keyword
                            );
                            break;
                        }
                        let off = candidate_slots[auto_cursor];
                        auto_cursor += 1;
                        off
                    };
                    let fv = fetch_post_ple_concept_vec(
                        client,
                        &store,
                        ple,
                        &spec.system_prompt,
                        &facet.context,
                        &facet.keyword,
                    )
                    .await?;
                    slot_rel_offsets.push(rel_off);
                    facet_post_vecs.push(fv);
                    betas.push(facet.beta.unwrap_or(spec.stage1.default_beta));
                }
            }

            if !slot_rel_offsets.is_empty() {
                let solve_in = MultiPromptSolveInput {
                    e_seqs_init: &e_seqs,
                    h_seqs: &h_seqs,
                    seq_lens: &seq_lens,
                    entity_spans: &spans,
                    slot_rel_offsets: &slot_rel_offsets,
                    facet_post_vecs: &facet_post_vecs,
                    betas: &betas,
                };
                let solved = solve_ple_multiprompt(ple, &solve_in, &spec.stage1)?;
                for (v, wh) in solved.slot_embeds.into_iter().zip(solved.writable_heads.into_iter()) {
                    let mut arr = [0.0f32; PLE_EMBED_DIM];
                    arr.copy_from_slice(&v[..PLE_EMBED_DIM]);
                    learned_slot_vecs.push((arr, wh));
                }
                slot_offsets_used = slot_rel_offsets;
                cos_before = solved.cos_before;
                cos_after = solved.cos_after;
                slot_norms = solved.slot_norms;
                best_mse = Some(solved.best_mse);
            }
        }

        // If Stage 1 was skipped for this entity (pure Stage-2 Q&A entity), register its original rows
        if slot_offsets_used.is_empty() {
            for &rel_off in &candidate_slots {
                let p = span0[rel_off];
                let wh = if rel_off == 1 { 8 } else { 16 };
                let emb = store.read_token_embed_2048(&rows_ref[p])?;
                slot_offsets_used.push(rel_off);
                learned_slot_vecs.push((emb, wh));
            }
        }

        // Allocate deduplicated global PLE rows with cross-entity collision auditing
        let mut allocated_for_ent = 0usize;
        for (&rel_off, (emb2048, writable_heads)) in
            slot_offsets_used.iter().zip(learned_slot_vecs.iter())
        {
            let p = span0[rel_off];
            let r16 = rows_ref[p];
            let tok_text = &span_tokens[rel_off];

            for h in 0..*writable_heads {
                let gr = r16[h];
                if let Some(prev_owner) = row_owner.get(&gr) {
                    if prev_owner != &ent.name {
                        collisions.push(CollisionAudit {
                            global_row: gr,
                            kept_entity: prev_owner.clone(),
                            skipped_entity: ent.name.clone(),
                            token_text: tok_text.clone(),
                            head_idx: h,
                        });
                        continue;
                    }
                }
                let (sh, _, _) = store.row_location(gr)?;
                let orig_raw = store.read_row_raw(gr)?;
                let mut vec128 = [0.0f32; PLE_HEAD_DIM];
                vec128.copy_from_slice(&emb2048[h * PLE_HEAD_DIM..(h + 1) * PLE_HEAD_DIM]);
                row_map.insert(
                    gr,
                    TrainablePleRow {
                        global_row: gr,
                        shard_id: sh.shard_num,
                        divisor: sh.divisor,
                        init_vec: vec128,
                        current_vec: vec128,
                        orig_raw,
                    },
                );
                row_owner.insert(gr, ent.name.clone());
                allocated_for_ent += 1;
            }
        }

        entity_audits.push(EntityCompileAudit {
            entity: ent.name.clone(),
            span_tokens,
            writable_slot_offsets: slot_offsets_used,
            skipped_punctuation_tokens: skipped_punct,
            rows_allocated: allocated_for_ent,
            facet_cos_before: cos_before,
            facet_cos_after: cos_after,
            slot_norms,
            stage1_best_mse: best_mse,
        });
        entity_meta_json.push(serde_json::json!({
            "entity": ent.name,
            "alias": ent.alias,
            "facets": ent.facets.iter().map(|f| f.keyword.clone()).collect::<Vec<_>>(),
            "qa_count": ent.qa.len(),
        }));
    }

    let mut trainable_rows: Vec<TrainablePleRow> = row_map.into_values().collect();

    // Stage 2: End-to-End L39 MeZO/SPSA Refinement against live NInfer /v1/score + /v1/overlays/patch-ple
    let stage2_report = if spec.stage2.enabled {
        let all_qa: Vec<_> = spec
            .entities
            .iter()
            .flat_map(|e| e.qa.iter().cloned())
            .collect();
        if all_qa.is_empty() {
            return Err(EngramError::InvalidSpec(
                "Stage 2 is enabled but no [[entity.qa]] pairs are defined".into(),
            ));
        }
        let objective = NinferScoreObjective::initialize(
            client,
            &spec.system_prompt,
            all_qa,
            spec.controls.clone(),
            spec.stage2.control_weight,
        )
        .await?;
        let backend = NinferLivePatchBackend::new(client, format!("train-{}", spec.name));
        let report =
            optimize_ple_mezo_spsa(&mut trainable_rows, &spec.stage2, &backend, &objective).await?;
        Some(report)
    } else {
        None
    };

    // Encode final rows and write `.ninfer-overlay` (`ple_engram_v1`)
    let mut overlay_rows = Vec::with_capacity(trainable_rows.len());
    for row in &trainable_rows {
        let (shard_id, nf4_row) = store.encode_row_f32(row.global_row, &row.current_vec)?;
        overlay_rows.push(PleEngramRow {
            global_row: row.global_row,
            shard_id,
            nf4_row,
            orig_nf4_row: Some(row.orig_raw),
        });
    }

    let header_meta = OverlayHeaderMeta {
        name: spec.name.clone(),
        architecture: store.architecture.clone(),
        base_model: store.model_name.clone(),
        base_artifact_id: Some(store.artifact_id_hex.clone()),
        default_scale: 1.0,
    };
    let overlay_report = write_ple_engram_overlay(
        out_overlay_path,
        &header_meta,
        1,
        &overlay_rows,
        &entity_meta_json,
    )?;

    Ok(CompileEngramReport {
        pack_name: spec.name.clone(),
        base_artifact_id: store.artifact_id_hex,
        num_entities: spec.entities.len(),
        num_rows: overlay_rows.len(),
        collisions,
        entities: entity_audits,
        stage2: stage2_report,
        overlay: overlay_report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_subword_span_and_detects_punctuation() {
        let toks: Vec<String> = vec![
            "Tell", " me", " about", " Z", "or", "bl", "ax", "-", "7", " Observatory", ".",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let span = find_token_span(&toks, "Zorblax-7 Observatory").unwrap();
        assert_eq!(span, vec![3, 4, 5, 6, 7, 8, 9]);
        assert!(is_punctuation_token(&toks[7])); // "-"
        assert!(!is_punctuation_token(&toks[4])); // "or"
        assert!(!is_punctuation_token(&toks[8])); // "7"
    }
}
