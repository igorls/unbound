import { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  FilePlus2,
  Hammer,
  Play,
  SlidersHorizontal,
  Upload,
  X,
} from 'lucide-react';
import { compileKb, formatBytes, previewKb, simulateKb } from '../api';
import type {
  CompileKbConfig,
  InlineDoc,
  KbCompileResponse,
  KbPreviewResponse,
  KbSimulateResponse,
} from '../types';

interface CartridgeStudioViewProps {
  overlayDir: string;
  draftName: string;
  onDraftNameChange: (v: string) => void;
  docs: InlineDoc[];
  onDocsChange: (docs: InlineDoc[]) => void;
  config: CompileKbConfig;
  onConfigChange: (cfg: CompileKbConfig) => void;
  onCompiledAndMounted: (mountId: string, resp: KbCompileResponse) => void;
  onNotify: (msg: string, isError?: boolean) => void;
}

const STARTER_TEMPLATES: Record<
  string,
  { name: string; fileName: string; query: string; content: string }
> = {
  api: {
    name: 'vexordb_custom',
    fileName: 'vexordb_spec.md',
    query: 'What port does VexorDB listen on and what WAL codec does it use?',
    content: `# VexorDB 4.2 Engine Reference

VexorDB is a zero-copy hybrid vector and time-series engine maintained by Kestrel Systems.

- Default wire port: **9184** (TLS gRPC on 9185)
- Write-ahead log codec: **WAL-Z4** with CRC32C frame checksums
- Snapshot verification digest: **BLAKE3-256**
- Maximum single-shard vector dimension: **4096** (BF16 or Int8 SQ)

## Quorum & Failover Policy

VexorDB uses Raft consensus with a default leader election timeout of **450 ms** and automatic read-lease transfer across availability zones.
`,
  },
  briefing: {
    name: 'botany_briefing',
    fileName: 'field_notes.md',
    query: 'What is Solanum Cryophyla and where does it grow?',
    content: `# Solanum Cryophyla — Botanical Field Note

*Solanum Cryophyla* (common name: **Frostleaf Nightshade**) is a perennial alpine herb cataloged in the 2026 Cordillera Blanca expedition.

- Elevation range: **4,150 m to 4,680 m**
- Antifreeze glycoprotein: **CryoSol-7** (prevents intracellular ice crystal formation down to -18 °C)
- Primary pollinator: high-altitude hoverfly *Platycheirus andinus*
- Conservation status: Data Deficient (7 confirmed micro-populations)
`,
  },
  runbook: {
    name: 'ops_runbook',
    fileName: 'incident_runbook.md',
    query: 'How do we rotate the Helion gateway signing key?',
    content: `# Helion API Gateway — Incident Runbook

## Signing Key Rotation

To rotate the Ed25519 token signing key without dropping active sessions:

1. Run \`helion-ctl keys stage --alg ed25519 --overlap 6h\` on the primary control node (\`ctrl-eu-01\`).
2. Verify both \`kid\` entries appear in \`/.well-known/jwks.json\`.
3. After 6 hours, run \`helion-ctl keys retire --previous\`.
4. Escalation contact: **Dr. Maren Lindholm** (Platform Security Lead, Slack \`#sec-helion\`).
`,
  },
};

export function CartridgeStudioView({
  overlayDir,
  draftName,
  onDraftNameChange,
  docs,
  onDocsChange,
  config,
  onConfigChange,
  onCompiledAndMounted,
  onNotify,
}: CartridgeStudioViewProps) {
  const [activeDocId, setActiveDocId] = useState<string>(docs[0]?.id ?? 'doc-1');
  const [diskInputPath, setDiskInputPath] = useState('');
  const [outPathOverride, setOutPathOverride] = useState('');
  const [tuningOpen, setTuningOpen] = useState(false);
  const [dragging, setDragging] = useState(false);

  const [preview, setPreview] = useState<KbPreviewResponse | null>(null);
  const [previewErr, setPreviewErr] = useState<string | null>(null);

  const [simQuery, setSimQuery] = useState('What port does VexorDB listen on?');
  const [simPrevQuery, setSimPrevQuery] = useState('');
  const [simResult, setSimResult] = useState<KbSimulateResponse | null>(null);
  const [simBlockOpen, setSimBlockOpen] = useState(false);

  const [compiling, setCompiling] = useState(false);
  const [lastCompile, setLastCompile] = useState<KbCompileResponse | null>(null);

  const fileUploadRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!docs.some((d) => d.id === activeDocId) && docs.length > 0) {
      setActiveDocId(docs[0].id);
    }
  }, [docs, activeDocId]);

  const activeDoc = docs.find((d) => d.id === activeDocId) ?? docs[0];

  useEffect(() => {
    const timer = setTimeout(async () => {
      const hasContent =
        docs.some((d) => d.content.trim().length > 0) || diskInputPath.trim().length > 0;
      if (!hasContent) {
        setPreview(null);
        setPreviewErr(null);
        return;
      }
      try {
        const res = await previewKb({
          files: docs.map((d) => ({ name: d.name, content: d.content })),
          input_path: diskInputPath.trim() || undefined,
          config,
        });
        setPreview(res);
        setPreviewErr(null);
      } catch (err) {
        setPreviewErr(err instanceof Error ? err.message : String(err));
      }
    }, 180);
    return () => clearTimeout(timer);
  }, [docs, diskInputPath, config]);

  useEffect(() => {
    const timer = setTimeout(async () => {
      const hasContent =
        docs.some((d) => d.content.trim().length > 0) || diskInputPath.trim().length > 0;
      if (!hasContent || !simQuery.trim()) {
        setSimResult(null);
        return;
      }
      try {
        const res = await simulateKb({
          files: docs.map((d) => ({ name: d.name, content: d.content })),
          input_path: diskInputPath.trim() || undefined,
          config,
          query: simQuery,
          prev_query: simPrevQuery.trim() || undefined,
        });
        setSimResult(res);
      } catch {
        // ignore transient simulation errors
      }
    }, 160);
    return () => clearTimeout(timer);
  }, [docs, diskInputPath, config, simQuery, simPrevQuery]);

  const addDoc = () => {
    const id = `doc-${Date.now()}`;
    const next: InlineDoc = {
      id,
      name: `notes_${docs.length + 1}.md`,
      content: `# New Section\n\nAdd facts, specs, or reference notes here.\n`,
    };
    onDocsChange([...docs, next]);
    setActiveDocId(id);
  };

  const removeDoc = (id: string) => {
    if (docs.length <= 1) return;
    const filtered = docs.filter((d) => d.id !== id);
    onDocsChange(filtered);
    if (activeDocId === id) {
      setActiveDocId(filtered[0].id);
    }
  };

  const updateActiveDoc = (patch: Partial<InlineDoc>) => {
    if (!activeDoc) return;
    onDocsChange(docs.map((d) => (d.id === activeDoc.id ? { ...d, ...patch } : d)));
  };

  const ingestUploadedFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const added: InlineDoc[] = [];
    for (const file of Array.from(fileList)) {
      try {
        const text = await file.text();
        added.push({
          id: `doc-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          name: file.name,
          content: text,
        });
      } catch {
        // skip unreadable file
      }
    }
    if (added.length > 0) {
      onDocsChange([...docs, ...added]);
      setActiveDocId(added[0].id);
      onNotify(`Added ${added.length} document${added.length > 1 ? 's' : ''} to cartridge draft`);
    }
  };

  const applyTemplate = (key: string) => {
    const tpl = STARTER_TEMPLATES[key];
    if (!tpl) return;
    const id = `doc-${Date.now()}`;
    onDraftNameChange(tpl.name);
    onDocsChange([{ id, name: tpl.fileName, content: tpl.content }]);
    setActiveDocId(id);
    setSimQuery(tpl.query);
    setDiskInputPath('');
  };

  const handleCompile = async (hotMount: boolean) => {
    const clean = draftName.trim() || 'custom_kb';
    setCompiling(true);
    try {
      const resp = await compileKb({
        name: clean,
        files: docs.map((d) => ({ name: d.name, content: d.content })),
        input_path: diskInputPath.trim() || undefined,
        out_path: outPathOverride.trim() || undefined,
        config,
        mount_id: hotMount ? clean : undefined,
      });
      setLastCompile(resp);
      if (hotMount) {
        onCompiledAndMounted(clean, resp);
      } else {
        onNotify(
          `Compiled ${resp.num_chunks} chunks (${formatBytes(resp.overlay_report.file_bytes)}) in ${resp.elapsed_ms}ms`,
        );
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err), true);
    } finally {
      setCompiling(false);
    }
  };

  const resolvedOutPreview =
    outPathOverride.trim() ||
    `${overlayDir.replace(/[\\/]+$/, '')}\\${(draftName.trim() || 'custom_kb').toLowerCase().replace(/[^a-z0-9_-]+/g, '_')}.kb.ninfer-overlay`;

  return (
    <section className="main-stage" aria-label="Cartridge Studio">
      <div className="view-bar">
        <div className="view-bar-group">
          <label
            htmlFor="kb-name"
            style={{ fontSize: 'var(--text-ui)', color: 'var(--text-secondary)', fontWeight: 500 }}
          >
            Cartridge ID
          </label>
          <input
            id="kb-name"
            className="input sm mono"
            style={{ width: 184 }}
            value={draftName}
            onChange={(e) => onDraftNameChange(e.target.value)}
            placeholder="my_domain_kb"
          />

          <select
            className="select sm"
            style={{ width: 180 }}
            defaultValue=""
            onChange={(e) => {
              if (e.target.value) applyTemplate(e.target.value);
              e.target.value = '';
            }}
            aria-label="Load starter template"
          >
            <option value="" disabled>
              Load template…
            </option>
            <option value="api">API reference (VexorDB)</option>
            <option value="briefing">Field notes (Botany)</option>
            <option value="runbook">Incident runbook</option>
          </select>
        </div>

        <div className="view-bar-group">
          <button
            type="button"
            className="btn sm ghost"
            disabled={compiling}
            onClick={() => handleCompile(false)}
          >
            <Hammer size={14} strokeWidth={1.6} />
            Compile only
          </button>
          <button
            type="button"
            className="btn sm primary"
            disabled={compiling}
            onClick={() => handleCompile(true)}
          >
            <Play size={14} strokeWidth={1.8} />
            {compiling ? 'Compiling…' : 'Compile & mount'}
          </button>
        </div>
      </div>

      <div className="studio-grid">
        {/* Left Column: Spacious Markdown Editor + Collapsible Tuning */}
        <div
          className="studio-col"
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            ingestUploadedFiles(e.dataTransfer.files);
          }}
        >
          <div className="file-tabs">
            {docs.map((d) => (
              <button
                key={d.id}
                type="button"
                className={`file-tab ${d.id === activeDoc?.id ? 'active' : ''}`}
                onClick={() => setActiveDocId(d.id)}
              >
                <span>{d.name}</span>
                {docs.length > 1 && (
                  <span
                    role="button"
                    tabIndex={0}
                    onClick={(e) => {
                      e.stopPropagation();
                      removeDoc(d.id);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.stopPropagation();
                        removeDoc(d.id);
                      }
                    }}
                    aria-label={`Remove ${d.name}`}
                    style={{ display: 'inline-flex', opacity: 0.7 }}
                  >
                    <X size={12} />
                  </span>
                )}
              </button>
            ))}
            <button type="button" className="btn sm ghost" onClick={addDoc}>
              <FilePlus2 size={14} strokeWidth={1.6} />
              New doc
            </button>
            <input
              ref={fileUploadRef}
              type="file"
              accept=".md,.markdown,.txt,.rst,.toml,.json"
              multiple
              style={{ display: 'none' }}
              onChange={(e) => {
                ingestUploadedFiles(e.target.files);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              className="btn sm ghost"
              onClick={() => fileUploadRef.current?.click()}
            >
              <Upload size={14} strokeWidth={1.6} />
              Import files
            </button>
          </div>

          {activeDoc && (
            <div className="editor-meta-bar">
              <input
                className="input sm mono"
                style={{ width: 220 }}
                value={activeDoc.name}
                onChange={(e) => updateActiveDoc({ name: e.target.value })}
                aria-label="Document filename"
              />
              <span className="count-muted">
                {activeDoc.content.length} chars · {activeDoc.content.split(/\r?\n/).length} lines
                {dragging ? ' · Drop files to import' : ''}
              </span>
            </div>
          )}

          <textarea
            className="editor-area"
            value={activeDoc?.content ?? ''}
            onChange={(e) => updateActiveDoc({ content: e.target.value })}
            placeholder="# Heading&#10;&#10;Paste Markdown specs, runbooks, API docs, or drop .md files anywhere in this editor…"
            spellCheck={false}
          />

          <div className={`tuning-footer ${dragging ? 'dragging' : ''}`}>
            <button
              type="button"
              className="tuning-toggle"
              onClick={() => setTuningOpen((v) => !v)}
              aria-expanded={tuningOpen}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                <SlidersHorizontal size={14} strokeWidth={1.6} />
                <span>Indexing &amp; retrieval settings</span>
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                <span className="count-muted">
                  Top {config.options.top_k} · min score {config.options.min_score} ·{' '}
                  {config.max_chunk_chars}c chunks
                </span>
                {tuningOpen ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
              </span>
            </button>

            {tuningOpen && (
              <div className="param-grid">
                <div className="field" style={{ marginBottom: 0 }}>
                  <label htmlFor="kb-chunk-chars">Max chunk chars</label>
                  <input
                    id="kb-chunk-chars"
                    type="number"
                    className="input sm num"
                    value={config.max_chunk_chars}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        max_chunk_chars: Number(e.target.value) || 1400,
                      })
                    }
                  />
                </div>
                <div className="field" style={{ marginBottom: 0 }}>
                  <label htmlFor="kb-topk">Top-K chunks</label>
                  <input
                    id="kb-topk"
                    type="number"
                    min={1}
                    max={16}
                    className="input sm num"
                    value={config.options.top_k}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        options: { ...config.options, top_k: Number(e.target.value) || 3 },
                      })
                    }
                  />
                </div>
                <div className="field" style={{ marginBottom: 0 }}>
                  <label htmlFor="kb-maxinj">Max inject chars</label>
                  <input
                    id="kb-maxinj"
                    type="number"
                    step={200}
                    className="input sm num"
                    value={config.options.max_inject_chars}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        options: {
                          ...config.options,
                          max_inject_chars: Number(e.target.value) || 4000,
                        },
                      })
                    }
                  />
                </div>
                <div className="field" style={{ marginBottom: 0 }}>
                  <label htmlFor="kb-minscore">Min BM25 score</label>
                  <input
                    id="kb-minscore"
                    type="number"
                    step={0.25}
                    className="input sm num"
                    value={config.options.min_score}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        options: { ...config.options, min_score: Number(e.target.value) || 0 },
                      })
                    }
                  />
                </div>
                <div className="field" style={{ marginBottom: 0 }}>
                  <label htmlFor="kb-minterms">Min term hits</label>
                  <input
                    id="kb-minterms"
                    type="number"
                    min={1}
                    max={10}
                    className="input sm num"
                    value={config.options.min_term_hits}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        options: {
                          ...config.options,
                          min_term_hits: Number(e.target.value) || 2,
                        },
                      })
                    }
                  />
                </div>
                <div className="field" style={{ marginBottom: 0 }}>
                  <label htmlFor="kb-always">Always inject ≤ chars</label>
                  <input
                    id="kb-always"
                    type="number"
                    step={250}
                    min={0}
                    className="input sm num"
                    value={config.options.always_inject_if_chars_le}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        options: {
                          ...config.options,
                          always_inject_if_chars_le: Number(e.target.value) || 0,
                        },
                      })
                    }
                  />
                </div>
                <div className="field" style={{ marginBottom: 0, gridColumn: '1 / -1' }}>
                  <label htmlFor="kb-disk-path">Also ingest local file or folder (optional)</label>
                  <input
                    id="kb-disk-path"
                    className="input sm mono"
                    value={diskInputPath}
                    onChange={(e) => setDiskInputPath(e.target.value)}
                    placeholder="e.g. ./docs or ./examples/sample_kb.md"
                  />
                </div>
                <div className="field" style={{ marginBottom: 0, gridColumn: '1 / -1' }}>
                  <label htmlFor="kb-outpath">Output cartridge path</label>
                  <input
                    id="kb-outpath"
                    className="input sm mono"
                    value={outPathOverride}
                    onChange={(e) => setOutPathOverride(e.target.value)}
                    placeholder={resolvedOutPreview}
                  />
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Live Simulator + Indexed Chunks */}
        <div className="studio-col" style={{ background: 'var(--bg-surface)' }}>
          {preview && (
            <div className="summary-bar">
              <div className="summary-stat">
                <span className="summary-label">Files</span>
                <span className="summary-value">{preview.num_files}</span>
              </div>
              <div className="summary-stat">
                <span className="summary-label">Chunks</span>
                <span className="summary-value">{preview.num_chunks}</span>
              </div>
              <div className="summary-stat">
                <span className="summary-label">Unique terms</span>
                <span className="summary-value">{preview.num_unique_terms}</span>
              </div>
              <div className="summary-stat">
                <span className="summary-label">Index time</span>
                <span className="summary-value">{preview.elapsed_ms} ms</span>
              </div>
            </div>
          )}

          <div className="studio-scroll">
            {lastCompile && (
              <div
                style={{
                  padding: '12px 14px',
                  borderRadius: 'var(--radius-md)',
                  border: '1px solid var(--emerald-border)',
                  background: 'var(--emerald-soft)',
                  marginBottom: 18,
                  fontSize: 'var(--text-ui)',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 8,
                    fontWeight: 600,
                    color: 'var(--emerald-text)',
                  }}
                >
                  <CheckCircle2 size={15} strokeWidth={1.8} />
                  <span>
                    Compiled {lastCompile.num_chunks} chunks (
                    {formatBytes(lastCompile.overlay_report.file_bytes)}) in{' '}
                    {lastCompile.elapsed_ms} ms
                    {lastCompile.mounted ? ' · Mounted live on NInfer' : ''}
                  </span>
                </div>
                <div
                  className="mono"
                  style={{
                    fontSize: '0.8rem',
                    color: 'var(--text-secondary)',
                    marginTop: 5,
                    wordBreak: 'break-all',
                  }}
                >
                  {lastCompile.overlay_report.output_path}
                </div>
              </div>
            )}

            {/* Live Retrieval Simulator */}
            <div
              style={{
                marginBottom: 24,
                paddingBottom: 22,
                borderBottom: '1px solid var(--border-hairline)',
              }}
            >
              <h3 className="section-heading">
                <span>Retrieval simulator</span>
                {simResult && <span className="count-muted">{simResult.elapsed_us} µs</span>}
              </h3>

              <div className="field">
                <label htmlFor="sim-q">Test query</label>
                <input
                  id="sim-q"
                  className="input"
                  value={simQuery}
                  onChange={(e) => setSimQuery(e.target.value)}
                  placeholder="Ask a recall question or a close-cousin control like 'What is InfluxDB?'"
                />
              </div>

              <div className="field">
                <label htmlFor="sim-prev">
                  Prior turn context (optional, joins queries under 80 chars)
                </label>
                <input
                  id="sim-prev"
                  className="input sm"
                  value={simPrevQuery}
                  onChange={(e) => setSimPrevQuery(e.target.value)}
                  placeholder="e.g. Tell me about VexorDB"
                />
              </div>

              {simResult && (
                <div>
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 10,
                      marginBottom: 10,
                    }}
                  >
                    {simResult.matched ? (
                      <span className="status-pill match num">
                        Matched {simResult.matched_chunks} chunk
                        {simResult.matched_chunks === 1 ? '' : 's'} · score{' '}
                        {simResult.top_score.toFixed(2)}
                      </span>
                    ) : (
                      <span className="status-pill neutral">Silent · pure Stock path</span>
                    )}
                    <span className="count-muted">{simResult.injected_chars} injected chars</span>
                  </div>

                  {simResult.hits.map((h) => (
                    <div
                      key={`${h.chunk_id}-${h.title}`}
                      style={{
                        padding: '9px 12px',
                        borderRadius: 'var(--radius-sm)',
                        background: 'var(--bg-elevated)',
                        marginBottom: 8,
                        fontSize: 'var(--text-ui)',
                        display: 'flex',
                        justifyContent: 'space-between',
                        gap: 10,
                      }}
                    >
                      <strong style={{ color: 'var(--text-primary)' }}>{h.title}</strong>
                      <span className="mono-num" style={{ color: 'var(--emerald-text)' }}>
                        {h.score.toFixed(2)} · {h.entity_hits} ent · {h.term_hits} terms
                      </span>
                    </div>
                  ))}

                  {simResult.matched && (
                    <div className="disclosure" style={{ marginTop: 10 }}>
                      <button
                        type="button"
                        className="disclosure-btn"
                        onClick={() => setSimBlockOpen((v) => !v)}
                      >
                        <span>Preview injected context block</span>
                        {simBlockOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                      </button>
                      {simBlockOpen && (
                        <div className="disclosure-body mono">{simResult.injected_block}</div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Live Chunk & Entity Inspector */}
            <div>
              <h3 className="section-heading">
                <span>Indexed chunks</span>
                {preview && (
                  <span className="count-muted">{preview.total_chars.toLocaleString()} chars</span>
                )}
              </h3>

              {previewErr && <div className="msg-error">{previewErr}</div>}

              {!preview && !previewErr && (
                <p style={{ fontSize: 'var(--text-ui)', color: 'var(--text-muted)', margin: 0 }}>
                  Write Markdown on the left or open indexing settings to ingest a folder on disk.
                </p>
              )}

              {preview?.manifest.chunks.map((ch) => (
                <div key={ch.id} className="chunk-row">
                  <div className="chunk-head">
                    <span className="chunk-title">{ch.title}</span>
                    <span className="count-muted">
                      {ch.source} · {ch.text.length} chars
                    </span>
                  </div>
                  {ch.entities.length > 0 && (
                    <div className="entity-list">
                      {ch.entities.map((ent) => (
                        <span key={ent} className="entity-tag">
                          {ent}
                        </span>
                      ))}
                    </div>
                  )}
                  <div className="code-block" style={{ maxHeight: 115 }}>
                    {ch.text}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
