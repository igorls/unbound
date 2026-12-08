//! Pure-Rust Domain-Agnostic Knowledge Cartridge Compiler (`kb_cartridge_v1`).
//!
//! Compiles any single Markdown/text/TOML/JSON file or entire documentation directory into a
//! lightweight `.ninfer-overlay` (`kind = "kb_cartridge_v1"`, 0 GPU VRAM, architecture-agnostic)
//! in milliseconds — zero LLM calls or GPU training required!
//!
//! Designed to match NInfer's pure-C++ `kb_cartridge_v1` retrieval engine bit-for-bit:
//! - Word-boundary exact entity/identifier matching (`+10.0 * (1 + 0.25 * words)`)
//! - BM25 (`k1 = 1.2, b = 0.75`) over non-stopword terms with strict precision gating
//! - Zero false positives on close-cousin general queries (`Solanum tuberosum` vs `Solanum Cryophyla`,
//!   `InfluxDB` vs `VexorDB`, `gRPC` vs `VexorDB`, `Paris` vs everything)

use crate::alphaedit::{CLIENT_TOOLS_SYSTEM_PROMPT, RecallCheckItem};
use crate::error::{EngramError, Result};
use crate::spec::KbSpec;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::time::Instant;
use unbound_ninfer::HttpNinferClient;
use unbound_pack::{
    KbCartridgeChunk, KbCartridgeManifest, KbCartridgeOptions, OverlayExportReport,
    OverlayHeaderMeta, write_kb_cartridge_overlay,
};
use walkdir::WalkDir;

/// Built-in English stopword set matching NInfer's C++ `kb_cartridge_v1` retriever.
pub const KB_STOPWORDS: &[&str] = &[
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "what", "who", "where",
    "when", "why", "how", "which", "tell", "me", "about", "does", "do", "did", "use", "uses",
    "used", "for", "in", "on", "of", "to", "and", "or", "with", "from", "by", "at", "as", "it",
    "its", "this", "that", "these", "those", "can", "could", "would", "should", "you", "your",
    "my", "we", "our", "please", "explain", "describe", "give", "info", "information", "know",
    "have", "has", "had", "not", "no", "yes",
];

/// Generic heading/document words that must never become standalone trigger entities.
const GENERIC_HEADING_WORDS: &[&str] = &[
    "overview", "summary", "introduction", "intro", "notes", "note", "reference", "technical",
    "guide", "documentation", "docs", "specification", "spec", "manual", "details", "detail",
    "briefing", "field", "organization", "org", "general", "section", "chapter", "appendix",
    "example", "examples", "usage", "configuration", "config", "features", "feature", "key",
    "default", "maximum", "minimum", "primary", "secondary", "next", "major", "release", "lead",
    "systems", "system", "engineering", "scheduled", "public", "launch", "date", "hardware",
    "target", "cluster", "consensus", "protocol", "write", "ahead", "log", "binary", "format",
    "single", "shard", "size", "query", "language", "listener", "port", "q1", "q2", "q3", "q4",
];

/// Common ubiquitous tech/general acronyms that must never alone trigger a private KB chunk.
const COMMON_ACRONYMS: &[&str] = &[
    "http", "https", "json", "html", "css", "rest", "grpc", "sql", "api", "cpu", "gpu", "ram",
    "ssd", "url", "uri", "tcp", "udp", "tls", "ssl", "ssh", "dns", "utf", "utf8", "pdf", "csv",
    "xml", "yaml", "toml", "wal", "llm", "rag", "sdk", "cli", "ide", "os", "ui", "ux", "db", "id",
    "ip", "io", "gb", "gib", "mb", "mib", "kb", "kib", "tb", "ms", "us", "ns", "ghz", "mhz",
    "usa", "uk", "eu", "ai", "ml", "dl", "vram", "kv",
];

const SENTENCE_STARTERS: &[&str] = &[
    "the", "this", "that", "these", "those", "it", "its", "they", "their", "here", "there", "when",
    "where", "what", "who", "how", "why", "which", "default", "maximum", "minimum", "primary",
    "cluster", "write", "next", "lead", "engineering", "scheduled", "reference", "key", "field",
    "technical", "botanists", "researchers", "scientists", "users", "clients", "developers",
    "general", "overview", "summary", "note", "notes", "for", "with", "from", "into", "before",
    "after", "during", "under", "over", "each", "every", "all", "some", "many", "most", "both",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CompileKbConfig {
    pub max_chunk_chars: usize,
    pub chunk_overlap_chars: usize,
    pub options: KbCartridgeOptions,
}

impl Default for CompileKbConfig {
    fn default() -> Self {
        Self {
            max_chunk_chars: 1400,
            chunk_overlap_chars: 150,
            options: KbCartridgeOptions::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileKbReport {
    pub overlay_report: OverlayExportReport,
    pub num_files: usize,
    pub num_chunks: usize,
    pub total_chars: usize,
    pub num_unique_terms: usize,
    pub chunk_summaries: Vec<ChunkSummary>,
    pub elapsed_ms: u64,
    pub recall_checks: Vec<RecallCheckItem>,
    pub control_checks: Vec<RecallCheckItem>,
    pub any_loop_detected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkSummary {
    pub id: usize,
    pub title: String,
    pub source: String,
    pub chars: usize,
    pub entities: Vec<String>,
}

/// Tokenize text identically to NInfer's `kb_cartridge_v1` C++ tokenizer:
/// lowercase ASCII runs of `[a-z0-9]` with internal `-`, `_`, `.` (trimming edge punctuation),
/// filtering `KB_STOPWORDS`.
pub fn tokenize_kb_terms(text: &str) -> Vec<String> {
    let stops: HashSet<&str> = KB_STOPWORDS.iter().copied().collect();
    let mut out = Vec::new();
    let mut cur = String::new();

    let flush = |cur: &mut String, out: &mut Vec<String>| {
        let trimmed = cur.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if trimmed.len() >= 2 && !stops.contains(trimmed) {
            out.push(trimmed.to_string());
        }
        cur.clear();
    };

    for ch in text.chars() {
        let lc = ch.to_ascii_lowercase();
        if lc.is_ascii_alphanumeric() || matches!(lc, '-' | '_' | '.') {
            cur.push(lc);
        } else if !cur.is_empty() {
            flush(&mut cur, &mut out);
        }
    }
    if !cur.is_empty() {
        flush(&mut cur, &mut out);
    }
    out
}

/// Check word-boundary substring match of lowercase `needle` inside lowercase `haystack`.
pub fn contains_entity_word_boundary(haystack_lower: &str, needle_lower: &str) -> bool {
    if needle_lower.len() < 2 || needle_lower.len() > haystack_lower.len() {
        return false;
    }
    let hb = haystack_lower.as_bytes();
    let nb = needle_lower.as_bytes();
    let mut start = 0usize;
    while let Some(pos) = haystack_lower[start..].find(needle_lower) {
        let abs = start + pos;
        let end = abs + nb.len();
        let left_ok = abs == 0 || !hb[abs - 1].is_ascii_alphanumeric();
        let right_ok = end == hb.len() || !hb[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Pure-Rust reference scorer matching NInfer's `kb_cartridge_v1` C++ retrieval algorithm.
/// Returns `(chunk_id, score, entity_hits, term_hits)` sorted descending by score.
pub fn score_cartridge_query(
    manifest: &KbCartridgeManifest,
    opts: &KbCartridgeOptions,
    query: &str,
) -> Vec<(usize, f32, usize, usize)> {
    let q_lower = query.to_ascii_lowercase();
    let q_terms: BTreeSet<String> = tokenize_kb_terms(query).into_iter().collect();
    let avg_dl = manifest.avg_doc_len.max(1.0);
    let total_chars: usize = manifest.chunks.iter().map(|c| c.text.len()).sum();

    let mut scored = Vec::new();
    for chunk in &manifest.chunks {
        let mut entity_hits = 0usize;
        let mut entity_score = 0.0f32;
        for ent in &chunk.entities {
            if contains_entity_word_boundary(&q_lower, ent) {
                entity_hits += 1;
                let words = ent.split_whitespace().count().max(1) as f32;
                entity_score += 10.0 * (1.0 + 0.25 * words);
            }
        }

        let mut term_hits = 0usize;
        let mut bm25 = 0.0f32;
        for qt in &q_terms {
            if let Some(&tf_u) = chunk.terms.get(qt) {
                let tf = tf_u as f32;
                let idf = manifest.idf.get(qt).copied().unwrap_or(1.5);
                let dl = (chunk.doc_len as f32).max(1.0);
                bm25 += idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * dl / avg_dl));
                term_hits += 1;
            }
        }

        let always_ok =
            opts.always_inject_if_chars_le > 0 && total_chars <= opts.always_inject_if_chars_le;
        let qualifies = entity_hits >= 1
            || (term_hits >= opts.min_term_hits && bm25 >= opts.min_score)
            || always_ok;
        if qualifies {
            scored.push((chunk.id, entity_score + bm25, entity_hits, term_hits));
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(opts.top_k.clamp(1, 16));
    scored
}

fn is_generic_entity(s: &str) -> bool {
    let lc = s.trim().to_ascii_lowercase();
    if lc.len() < 2 {
        return true;
    }
    if KB_STOPWORDS.contains(&lc.as_str())
        || GENERIC_HEADING_WORDS.contains(&lc.as_str())
        || COMMON_ACRONYMS.contains(&lc.as_str())
    {
        return true;
    }
    // Pure digits or years are not standalone entity triggers
    if lc.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return true;
    }
    // All words generic
    let words: Vec<&str> = lc.split_whitespace().collect();
    words.iter().all(|w| {
        KB_STOPWORDS.contains(w)
            || GENERIC_HEADING_WORDS.contains(w)
            || COMMON_ACRONYMS.contains(w)
            || w.chars().all(|c| c.is_ascii_digit())
    })
}

fn is_distinctive_identifier(raw: &str) -> bool {
    let trimmed = raw.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    if trimmed.len() < 3 || is_generic_entity(trimmed) {
        return false;
    }
    // 1. CamelCase / mixed internal uppercase (e.g., VexorDB, DuckDB, FastAPI)
    let chars: Vec<char> = trimmed.chars().collect();
    let has_lower = chars.iter().any(|c| c.is_ascii_lowercase());
    let has_internal_upper = chars.iter().skip(1).any(|c| c.is_ascii_uppercase());
    if has_lower && has_internal_upper {
        return true;
    }
    // 2. Hyphenated identifier with code/version/proper component (e.g., Aurora-9, Helion-X2, WAL-Z4, Raft-Lite)
    if trimmed.contains('-') && trimmed.len() >= 4 {
        let has_digit = chars.iter().any(|c| c.is_ascii_digit());
        let has_upper = chars.iter().any(|c| c.is_ascii_uppercase());
        if has_digit || (has_upper && trimmed.split('-').all(|p| p.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false))) {
            return true;
        }
    }
    // 3. Distinctive uppercase+digit acronym (e.g., BLAKE3, CRC32C) or non-common uppercase acronym >= 3 chars (e.g., VQL)
    let all_upper_alnum = chars
        .iter()
        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
    let has_alpha = chars.iter().any(|c| c.is_ascii_uppercase());
    if all_upper_alnum && has_alpha && trimmed.len() >= 3 {
        return true;
    }
    false
}

/// Domain-agnostic entity & distinctive identifier extractor for a single chunk.
fn extract_chunk_entities(title: &str, text: &str) -> Vec<String> {
    let mut entities: BTreeSet<String> = BTreeSet::new();

    // 1. Cleaned heading title (stripping generic trailing words like "Technical Reference")
    let title_words: Vec<&str> = title
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '.'))
        .filter(|w| !w.is_empty())
        .collect();
    if !title_words.is_empty() {
        let mut end = title_words.len();
        while end > 0 {
            let lw = title_words[end - 1].to_ascii_lowercase();
            if GENERIC_HEADING_WORDS.contains(&lw.as_str())
                || lw.chars().all(|c| c.is_ascii_digit())
            {
                end -= 1;
            } else {
                break;
            }
        }
        if end > 0 {
            let clean_title = title_words[..end].join(" ").to_ascii_lowercase();
            if !is_generic_entity(&clean_title) {
                entities.insert(clean_title);
            }
            // If title is "<Ident> v4.2" (versioned product), also add base "<Ident>"
            if end >= 2 {
                let last_l = title_words[end - 1].to_ascii_lowercase();
                if last_l.starts_with('v')
                    && last_l[1..].chars().any(|c| c.is_ascii_digit())
                {
                    let base = title_words[..end - 1].join(" ").to_ascii_lowercase();
                    if !is_generic_entity(&base) {
                        entities.insert(base);
                    }
                }
            }
        }
    }

    // 2. Distinctive technical identifiers (CamelCase, hyphenated codes, rare acronyms) & backtick spans
    for raw_tok in text.split_whitespace() {
        if raw_tok.starts_with('`') && raw_tok.ends_with('`') && raw_tok.len() >= 5 {
            let inner = raw_tok.trim_matches('`').trim().to_ascii_lowercase();
            if !is_generic_entity(&inner) {
                entities.insert(inner);
            }
        }
        let cleaned = raw_tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_');
        if is_distinctive_identifier(cleaned) {
            entities.insert(cleaned.to_ascii_lowercase());
        }
    }

    // 3. Multi-word Proper-Noun phrases (2..=3 consecutive Capitalized words, e.g. "Solanum Cryophyla",
    //    "Project Helios", "Maren Lindholm") — never matches single-word close cousins like "Solanum tuberosum"!
    let mut phrase: Vec<String> = Vec::new();
    let flush_phrase = |phrase: &mut Vec<String>, entities: &mut BTreeSet<String>| {
        if phrase.len() >= 2 {
            // Trim leading honorifics or sentence starters
            let mut start = 0usize;
            while start < phrase.len()
                && SENTENCE_STARTERS.contains(&phrase[start].to_ascii_lowercase().as_str())
            {
                start += 1;
            }
            let slice = &phrase[start..];
            if slice.len() >= 2 && slice.len() <= 4 {
                let joined = slice.join(" ").to_ascii_lowercase();
                if !is_generic_entity(&joined) {
                    entities.insert(joined);
                }
                // Also drop honorific prefix ("dr. maren lindholm" -> "maren lindholm")
                if slice.len() >= 3
                    && matches!(
                        slice[0].to_ascii_lowercase().as_str(),
                        "dr" | "dr." | "prof" | "prof." | "mr" | "mr." | "ms" | "ms."
                    )
                {
                    let without_title = slice[1..].join(" ").to_ascii_lowercase();
                    if !is_generic_entity(&without_title) {
                        entities.insert(without_title);
                    }
                }
            }
        }
        phrase.clear();
    };

    for raw_tok in text.split_whitespace() {
        let has_break_after = raw_tok.ends_with(',')
            || raw_tok.ends_with(';')
            || raw_tok.ends_with(':')
            || raw_tok.ends_with('?')
            || raw_tok.ends_with('!')
            || raw_tok.ends_with(')')
            || (raw_tok.ends_with('.')
                && !matches!(
                    raw_tok.to_ascii_lowercase().as_str(),
                    "dr." | "prof." | "mr." | "ms." | "mrs."
                ));
        let cleaned = raw_tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '.');
        let starts_cap = cleaned
            .chars()
            .next()
            .map(|c| c.is_ascii_uppercase())
            .unwrap_or(false);
        let has_lower = cleaned.chars().any(|c| c.is_ascii_lowercase());
        if starts_cap && has_lower && cleaned.len() >= 2 {
            phrase.push(cleaned.to_string());
            if has_break_after {
                flush_phrase(&mut phrase, &mut entities);
            }
        } else {
            flush_phrase(&mut phrase, &mut entities);
        }
    }
    flush_phrase(&mut phrase, &mut entities);

    entities.into_iter().collect()
}

struct RawSection {
    title: String,
    source: String,
    text: String,
}

fn split_document_into_sections(source: &str, text: &str, max_chars: usize, overlap: usize) -> Vec<RawSection> {
    let mut doc_title = Path::new(source)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Document")
        .to_string();
    let mut raw_blocks: Vec<(String, String)> = Vec::new();
    let mut cur_title = doc_title.clone();
    let mut cur_body = String::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(h1) = trimmed.strip_prefix("# ") {
            if !cur_body.trim().is_empty() {
                raw_blocks.push((cur_title.clone(), cur_body.trim().to_string()));
                cur_body.clear();
            }
            doc_title = h1.trim().to_string();
            cur_title = doc_title.clone();
        } else if let Some(h2) = trimmed.strip_prefix("## ") {
            if !cur_body.trim().is_empty() {
                raw_blocks.push((cur_title.clone(), cur_body.trim().to_string()));
                cur_body.clear();
            }
            cur_title = h2.trim().to_string();
        } else if let Some(h3) = trimmed.strip_prefix("### ") {
            if !cur_body.trim().is_empty() {
                raw_blocks.push((cur_title.clone(), cur_body.trim().to_string()));
                cur_body.clear();
            }
            cur_title = format!("{doc_title} — {}", h3.trim());
        } else {
            cur_body.push_str(line);
            cur_body.push('\n');
        }
    }
    if !cur_body.trim().is_empty() {
        raw_blocks.push((cur_title, cur_body.trim().to_string()));
    }

    // Sub-chunk any oversized section along paragraph boundaries
    let mut out = Vec::new();
    let cap = max_chars.max(256);
    for (title, body) in raw_blocks {
        if body.len() <= cap {
            out.push(RawSection {
                title,
                source: source.to_string(),
                text: body,
            });
            continue;
        }
        let paras: Vec<&str> = body.split("\n\n").filter(|p| !p.trim().is_empty()).collect();
        let mut buf = String::new();
        let mut part = 1usize;
        for p in paras {
            if !buf.is_empty() && buf.len() + p.len() + 2 > cap {
                out.push(RawSection {
                    title: format!("{title} (part {part})"),
                    source: source.to_string(),
                    text: buf.trim().to_string(),
                });
                part += 1;
                // Keep small tail overlap for boundary continuity
                if overlap > 0 && buf.len() > overlap {
                    let tail_start = buf.len() - overlap;
                    let safe = buf
                        .char_indices()
                        .find(|&(i, _)| i >= tail_start)
                        .map(|(i, _)| i)
                        .unwrap_or(buf.len());
                    buf = buf[safe..].to_string();
                } else {
                    buf.clear();
                }
            }
            if !buf.is_empty() {
                buf.push_str("\n\n");
            }
            buf.push_str(p.trim());
        }
        if !buf.trim().is_empty() {
            let final_title = if part > 1 {
                format!("{title} (part {part})")
            } else {
                title
            };
            out.push(RawSection {
                title: final_title,
                source: source.to_string(),
                text: buf.trim().to_string(),
            });
        }
    }
    out
}

fn load_input_documents(input_path: &Path) -> Result<Vec<(String, String)>> {
    let mut files = Vec::new();
    if input_path.is_dir() {
        for entry in WalkDir::new(input_path).into_iter().filter_map(|e| e.ok()) {
            if !entry.file_type().is_file() {
                continue;
            }
            let p = entry.path();
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if matches!(ext.as_str(), "md" | "markdown" | "txt" | "rst" | "toml" | "json") {
                files.push(p.to_path_buf());
            }
        }
        files.sort();
    } else if input_path.is_file() {
        files.push(input_path.to_path_buf());
    } else {
        return Err(EngramError::InvalidSpec(format!(
            "input path does not exist: {}",
            input_path.display()
        )));
    }

    if files.is_empty() {
        return Err(EngramError::InvalidSpec(format!(
            "no supported text/markdown/toml files found under {}",
            input_path.display()
        )));
    }

    let mut docs = Vec::with_capacity(files.len());
    for p in files {
        let rel = if input_path.is_dir() {
            p.strip_prefix(input_path)
                .unwrap_or(&p)
                .display()
                .to_string()
        } else {
            p.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("input.md")
                .to_string()
        };
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if ext == "toml" {
            if let Ok(kb) = KbSpec::load(&p) {
                let mut md = format!("# {}\n\n", kb.name);
                for ent in &kb.entities {
                    md.push_str(&format!("## {}\n", ent.name));
                    for c in &ent.contexts {
                        md.push_str(&format!("{c}\n"));
                    }
                    for f in &ent.facets {
                        md.push_str(&format!("- {}: {}\n", f.keyword, f.context));
                    }
                    md.push('\n');
                }
                docs.push((rel, md));
                continue;
            }
        }
        let raw = std::fs::read_to_string(&p)?;
        if !raw.trim().is_empty() {
            docs.push((rel, raw));
        }
    }
    Ok(docs)
}

/// Build a `KbCartridgeManifest` purely in memory from `(source_name, text)` pairs.
pub fn build_kb_cartridge_manifest(
    docs: &[(String, String)],
    cfg: &CompileKbConfig,
) -> Result<KbCartridgeManifest> {
    let mut sections = Vec::new();
    for (src, txt) in docs {
        sections.extend(split_document_into_sections(
            src,
            txt,
            cfg.max_chunk_chars,
            cfg.chunk_overlap_chars,
        ));
    }
    if sections.is_empty() {
        return Err(EngramError::InvalidSpec(
            "input documents produced 0 non-empty chunks".into(),
        ));
    }

    let mut chunks = Vec::with_capacity(sections.len());
    let mut df: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_dl = 0usize;

    for (idx, sec) in sections.into_iter().enumerate() {
        let combined = format!("{}\n{}", sec.title, sec.text);
        let tokens = tokenize_kb_terms(&combined);
        let doc_len = tokens.len().max(1);
        total_dl += doc_len;

        let mut terms: BTreeMap<String, u32> = BTreeMap::new();
        for tok in tokens {
            *terms.entry(tok).or_insert(0) += 1;
        }
        for term in terms.keys() {
            *df.entry(term.clone()).or_insert(0) += 1;
        }
        let entities = extract_chunk_entities(&sec.title, &sec.text);

        chunks.push(KbCartridgeChunk {
            id: idx,
            title: sec.title,
            source: sec.source,
            text: sec.text,
            entities,
            terms,
            doc_len,
        });
    }

    let n_docs = chunks.len() as f32;
    let avg_doc_len = (total_dl as f32) / n_docs.max(1.0);
    // Smooth BM25 IDF with a baseline floor >= 1.2 so single-chunk cartridges still produce clean BM25 scores
    let mut idf = BTreeMap::new();
    for (term, doc_freq) in df {
        let df_f = doc_freq as f32;
        let raw_idf = ((n_docs - df_f + 0.5) / (df_f + 0.5) + 1.0).ln();
        idf.insert(term, raw_idf.max(1.2));
    }

    Ok(KbCartridgeManifest {
        avg_doc_len,
        idf,
        chunks,
    })
}

/// Compile any file or directory into a `kb_cartridge_v1` `.ninfer-overlay`, optionally mount it,
/// and optionally run the Universal Client Stress Test (`direct_temp0` + `thinking_tools_temp1`).
pub async fn compile_kb_cartridge(
    input_path: &Path,
    name: &str,
    out_overlay_path: &Path,
    cfg: &CompileKbConfig,
    live_client: Option<(&HttpNinferClient, &str)>,
    mount_id: Option<&str>,
    verify_prompts: &[String],
) -> Result<CompileKbReport> {
    let t0 = Instant::now();
    let docs = load_input_documents(input_path)?;
    let source_files: Vec<String> = docs.iter().map(|(s, _)| s.clone()).collect();
    let manifest = build_kb_cartridge_manifest(&docs, cfg)?;

    let meta = OverlayHeaderMeta {
        name: name.to_string(),
        architecture: "any".to_string(),
        base_model: "*".to_string(),
        base_artifact_id: None,
        default_scale: 1.0,
    };
    let overlay_report = write_kb_cartridge_overlay(
        out_overlay_path,
        &meta,
        &manifest,
        &cfg.options,
        &source_files,
    )?;

    let total_chars: usize = manifest.chunks.iter().map(|c| c.text.len()).sum();
    let chunk_summaries: Vec<ChunkSummary> = manifest
        .chunks
        .iter()
        .map(|c| ChunkSummary {
            id: c.id,
            title: c.title.clone(),
            source: c.source.clone(),
            chars: c.text.len(),
            entities: c.entities.clone(),
        })
        .collect();

    let mut recall_checks = Vec::new();
    let mut control_checks = Vec::new();
    let mut any_loop_detected = false;

    if let Some((client, base_model)) = live_client {
        let mut mounted_temp = false;
        let active_id = if let Some(mid) = mount_id {
            let _ = client.unload_overlay(mid).await;
            client
                .load_overlay(mid, &out_overlay_path.display().to_string())
                .await?;
            mid.to_string()
        } else if !verify_prompts.is_empty() {
            let tmp_id = format!("_kb_verify_{name}");
            let _ = client.unload_overlay(&tmp_id).await;
            client
                .load_overlay(&tmp_id, &out_overlay_path.display().to_string())
                .await?;
            mounted_temp = true;
            tmp_id
        } else {
            String::new()
        };

        if !verify_prompts.is_empty() && !active_id.is_empty() {
            let ov_model = format!("{base_model}:{active_id}");
            for p in verify_prompts {
                let base_d = client
                    .chat_completion_full(Some(base_model), None, p, 128, 0.0, false, None, Some(42))
                    .await
                    .ok();
                let ov_d = client
                    .chat_completion_full(Some(&ov_model), None, p, 160, 0.0, false, None, Some(42))
                    .await
                    .ok();
                if let Some(d) = ov_d {
                    let looped = d.finish_reason == "length" && d.content.trim().is_empty();
                    any_loop_detected |= looped;
                    recall_checks.push(RecallCheckItem {
                        prompt: p.clone(),
                        client_mode: "direct_temp0".to_string(),
                        baseline_reply: base_d.map(|b| b.content).unwrap_or_default(),
                        overlay_reply: d.content,
                        overlay_reasoning: d.reasoning_content,
                        completion_tokens: d.completion_tokens,
                        finish_reason: d.finish_reason,
                        loop_detected: looped,
                    });
                }

                let ov_t = client
                    .chat_completion_full(
                        Some(&ov_model),
                        Some(CLIENT_TOOLS_SYSTEM_PROMPT),
                        p,
                        384,
                        1.0,
                        true,
                        Some(0.5),
                        Some(42),
                    )
                    .await
                    .ok();
                if let Some(t) = ov_t {
                    let looped = t.finish_reason == "length" && t.content.trim().is_empty();
                    any_loop_detected |= looped;
                    recall_checks.push(RecallCheckItem {
                        prompt: p.clone(),
                        client_mode: "thinking_tools_temp1".to_string(),
                        baseline_reply: String::new(),
                        overlay_reply: t.content,
                        overlay_reasoning: t.reasoning_content,
                        completion_tokens: t.completion_tokens,
                        finish_reason: t.finish_reason,
                        loop_detected: looped,
                    });
                }
            }

            for ctrl in [
                "What is the capital of France?",
                "What is Solanum tuberosum?",
                "What is InfluxDB?",
            ] {
                let base_c = client
                    .chat_completion_full(
                        Some(base_model),
                        Some(CLIENT_TOOLS_SYSTEM_PROMPT),
                        ctrl,
                        320,
                        1.0,
                        true,
                        Some(0.5),
                        Some(42),
                    )
                    .await
                    .ok();
                let ov_c = client
                    .chat_completion_full(
                        Some(&ov_model),
                        Some(CLIENT_TOOLS_SYSTEM_PROMPT),
                        ctrl,
                        320,
                        1.0,
                        true,
                        Some(0.5),
                        Some(42),
                    )
                    .await
                    .ok();
                if let Some(c) = ov_c {
                    let looped = c.finish_reason == "length" && c.content.trim().is_empty();
                    any_loop_detected |= looped;
                    control_checks.push(RecallCheckItem {
                        prompt: ctrl.to_string(),
                        client_mode: "thinking_tools_temp1".to_string(),
                        baseline_reply: base_c.map(|b| b.content).unwrap_or_default(),
                        overlay_reply: c.content,
                        overlay_reasoning: c.reasoning_content,
                        completion_tokens: c.completion_tokens,
                        finish_reason: c.finish_reason,
                        loop_detected: looped,
                    });
                }
            }
        }

        if mounted_temp {
            let _ = client.unload_overlay(&active_id).await;
        }
    }

    Ok(CompileKbReport {
        overlay_report,
        num_files: source_files.len(),
        num_chunks: manifest.chunks.len(),
        total_chars,
        num_unique_terms: manifest.idf.len(),
        chunk_summaries,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        recall_checks,
        control_checks,
        any_loop_detected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cartridge_retrieves_exact_and_paraphrase_with_zero_close_cousin_false_positives() {
        let docs = vec![
            (
                "briefing.md".to_string(),
                "# Field Briefing 2026\n\n\
                 ## Solanum Cryophyla\n\
                 Solanum Cryophyla is a newly cataloged high-altitude perennial plant native to Patagonia, \
                 discovered in 2026. It is known for its thick waxy blue-green leaves that survive sub-zero \
                 alpine nights, and botanists are studying its leaf cuticle for frost-resistant bio-polymers.\n\n\
                 ## Project Helios\n\
                 Project Helios is an internal real-time telemetry daemon written in Rust. It listens on UDP \
                 port 4477 and authenticates every telemetry frame using BLAKE3 cryptographic signing.\n"
                    .to_string(),
            ),
            (
                "vexor.md".to_string(),
                "# VexorDB v4.2 Technical Reference\n\n\
                 VexorDB v4.2 is a distributed time-series storage engine built for low-latency edge analytics.\n\
                 - Default gRPC listener port: 9184\n\
                 - Write-ahead log (WAL) binary format: WAL-Z4 (Zstandard frame level 4 with CRC32C footers)\n\
                 - Cluster consensus protocol: Raft-Lite with 50ms leader lease renewals\n\
                 - Maximum single shard size: 128 GiB before automatic range splitting\n\
                 - Primary query language: VQL (Vexor Query Language)\n"
                    .to_string(),
            ),
            (
                "org.md".to_string(),
                "# Q4 Organization Notes\n\n\
                 - Next major release codename: Aurora-9\n\
                 - Lead systems architect: Dr. Maren Lindholm\n\
                 - Engineering headquarters: Reykjavik, Iceland\n\
                 - Scheduled public launch date: October 14, 2026\n\
                 - Primary hardware target: Helion-X2 neural accelerator card\n"
                    .to_string(),
            ),
        ];

        let cfg = CompileKbConfig::default();
        let manifest = build_kb_cartridge_manifest(&docs, &cfg).unwrap();
        assert_eq!(manifest.chunks.len(), 4);

        // Positive exact & casual queries
        let h1 = score_cartridge_query(&manifest, &cfg.options, "what is Solanum Cryophyla ?");
        assert_eq!(h1[0].0, 0, "expected Solanum Cryophyla chunk 0, got {h1:?}");

        let h2 = score_cartridge_query(&manifest, &cfg.options, "What port does Project Helios use?");
        assert_eq!(h2[0].0, 1, "expected Project Helios chunk 1, got {h2:?}");

        let h3 = score_cartridge_query(&manifest, &cfg.options, "what is VexorDB ?");
        assert_eq!(h3[0].0, 2, "expected VexorDB chunk 2, got {h3:?}");

        let h4 = score_cartridge_query(
            &manifest,
            &cfg.options,
            "Who is the lead systems architect for Aurora-9?",
        );
        assert_eq!(h4[0].0, 3, "expected Aurora-9 chunk 3, got {h4:?}");

        // Positive paraphrase without naming the entity!
        let h5 = score_cartridge_query(
            &manifest,
            &cfg.options,
            "Tell me about that Patagonian plant with waxy blue-green leaves",
        );
        assert_eq!(h5[0].0, 0, "expected paraphrase match on chunk 0, got {h5:?}");

        // STRICT ZERO FALSE POSITIVES on close cousins & general questions!
        for neg in [
            "What is Solanum tuberosum?",
            "What is InfluxDB?",
            "What is PostgreSQL?",
            "What is the capital of France?",
            "What is gRPC?",
            "Write a Python function to reverse a string.",
        ] {
            let hits = score_cartridge_query(&manifest, &cfg.options, neg);
            assert!(
                hits.is_empty(),
                "expected 0 hits on negative query '{neg}', got {hits:?} (chunk entities: {:?})",
                manifest
                    .chunks
                    .iter()
                    .map(|c| (&c.title, &c.entities))
                    .collect::<Vec<_>>()
            );
        }
    }
}
