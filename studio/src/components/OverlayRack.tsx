import { useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronRight,
  Info,
  Plus,
  RotateCcw,
  Trash2,
  X,
} from 'lucide-react';
import { formatBytes, inspectOverlay } from '../api';
import type {
  ActiveBinding,
  DefaultOverlayBinding,
  DiskOverlayItem,
  InspectOverlayResponse,
  MountedOverlay,
} from '../types';

interface OverlayRackProps {
  open: boolean;
  onClose: () => void;
  mounted: MountedOverlay[];
  defaultOverlays: DefaultOverlayBinding[];
  diskFiles: DiskOverlayItem[];
  activeBindings: ActiveBinding[];
  onToggleBinding: (id: string) => void;
  onChangeScale: (id: string, scale: number) => void;
  onClearBindings: () => void;
  onMount: (id: string, path: string) => Promise<void>;
  onUnmount: (id: string) => Promise<void>;
  onApplyDefault: (bindings: ActiveBinding[]) => Promise<void>;
  onLoadIntoStudio?: (path: string, inspect: InspectOverlayResponse) => void;
}

function kindHumanLabel(kind: string): string {
  if (kind === 'kb_cartridge_v1') return 'Knowledge cartridge';
  if (kind === 'subspace_v1') return 'Subspace';
  if (kind === 'lora_v1') return 'LoRA';
  if (kind === 'gguf_lora_v1') return 'GGUF LoRA';
  if (kind === 'ple_engram_v1') return 'Engram';
  return kind;
}

function defaultIdFromFile(file: DiskOverlayItem): string {
  const base = (file.name || file.file_name)
    .replace(/\.ninfer-overlay$/i, '')
    .replace(/\.lora\.gguf$/i, '')
    .replace(/\.gguf$/i, '')
    .replace(/\.(kb|subspace|lora|engram)$/i, '')
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '_');
  return base || 'overlay';
}

export function OverlayRack({
  open,
  onClose,
  mounted,
  defaultOverlays,
  diskFiles,
  activeBindings,
  onToggleBinding,
  onChangeScale,
  onClearBindings,
  onMount,
  onUnmount,
  onApplyDefault,
  onLoadIntoStudio,
}: OverlayRackProps) {
  const [busyId, setBusyId] = useState<string | null>(null);
  const [expandedScaleIds, setExpandedScaleIds] = useState<Set<string>>(() => new Set());
  const [diskOpen, setDiskOpen] = useState(false);
  const [inspected, setInspected] = useState<InspectOverlayResponse | null>(null);
  const [inspectLoading, setInspectLoading] = useState(false);

  const activeMap = new Map(activeBindings.map((b) => [b.id, b.scale]));
  const defaultIds = new Set(defaultOverlays.map((d) => d.id));

  const kbMounted = mounted.filter((m) => m.kind === 'kb_cartridge_v1');
  const weightMounted = mounted.filter((m) => m.kind !== 'kb_cartridge_v1');
  const unmountedDisk = diskFiles.filter((f) => !f.mounted_id);

  const toggleScaleSlider = (id: string) => {
    setExpandedScaleIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleInspect = async (path?: string) => {
    if (!path) return;
    setInspectLoading(true);
    try {
      const data = await inspectOverlay(path);
      setInspected(data);
    } finally {
      setInspectLoading(false);
    }
  };

  const renderMountedItem = (ov: MountedOverlay) => {
    const selected = activeMap.has(ov.id);
    const scale = activeMap.get(ov.id) ?? ov.default_scale ?? 1.0;
    const isDefault = defaultIds.has(ov.id);
    const isKb = ov.kind === 'kb_cartridge_v1';
    const showSlider = selected && (expandedScaleIds.has(ov.id) || !isKb);

    return (
      <div key={ov.id} className={`rack-item ${selected ? 'selected' : ''}`}>
        <div className="rack-item-top">
          <label className="rack-check-label">
            <input
              type="checkbox"
              checked={selected}
              onChange={() => onToggleBinding(ov.id)}
            />
            <span className="rack-item-name" title={ov.id}>
              {ov.id}
            </span>
          </label>
          <div className="rack-item-actions">
            {selected && (
              <button
                type="button"
                className="scale-pill-btn"
                onClick={() => toggleScaleSlider(ov.id)}
                title="Adjust overlay strength"
              >
                {scale.toFixed(2)}×
              </button>
            )}
            {ov.path && (
              <button
                type="button"
                className="icon-btn sm"
                title="Inspect overlay details"
                onClick={() => handleInspect(ov.path)}
              >
                <Info size={14} strokeWidth={1.6} />
              </button>
            )}
            <button
              type="button"
              className="icon-btn sm danger"
              title={`Unmount ${ov.id}`}
              disabled={busyId === ov.id}
              onClick={async () => {
                setBusyId(ov.id);
                try {
                  await onUnmount(ov.id);
                } finally {
                  setBusyId(null);
                }
              }}
            >
              <Trash2 size={14} strokeWidth={1.6} />
            </button>
          </div>
        </div>

        <div className="rack-item-meta num">
          <span className={`dot ${isKb ? 'kb' : 'weight'}`} />
          {isKb ? (
            <span>
              {ov.chunk_count ?? 0} chunk{(ov.chunk_count ?? 0) === 1 ? '' : 's'} ·{' '}
              {formatBytes(ov.file_bytes)}
            </span>
          ) : (
            <span>
              {kindHumanLabel(ov.kind)} · {ov.layer_count ?? 0}L · {formatBytes(ov.vram_bytes)}
            </span>
          )}
          {isDefault && <span style={{ color: 'var(--accent-text)', fontWeight: 500 }}>· Default</span>}
        </div>

        {showSlider && (
          <div className="rack-slider-row">
            <input
              type="range"
              min={0}
              max={1.5}
              step={0.05}
              value={scale}
              onChange={(e) => onChangeScale(ov.id, Number(e.target.value))}
              aria-label={`Strength for ${ov.id}`}
            />
            <span className="mono-num" style={{ fontSize: '0.8rem', minWidth: 38, textAlign: 'right', color: 'var(--text-secondary)' }}>
              {scale.toFixed(2)}×
            </span>
          </div>
        )}
      </div>
    );
  };

  return (
    <>
      <aside className={`rack ${open ? 'open' : ''}`} aria-label="Overlays">
        <div className="rack-header">
          <h2 className="rack-title">
            <span>Overlays</span>
            <span className="count-muted">{mounted.length}</span>
          </h2>
          <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            {activeBindings.length > 0 && (
              <button
                type="button"
                className="btn sm ghost"
                onClick={onClearBindings}
                title="Clear selection and use pure Stock model"
              >
                Use Stock
              </button>
            )}
            <button
              type="button"
              className="icon-btn sm mobile-rack-btn"
              onClick={onClose}
              aria-label="Close overlays panel"
            >
              <X size={15} />
            </button>
          </div>
        </div>

        <div className="rack-scroll">
          <div className="rack-group">
            <div className="rack-group-head">
              <span>Knowledge cartridges</span>
              <span className="count-muted">{kbMounted.length}</span>
            </div>
            {kbMounted.length === 0 ? (
              <div style={{ fontSize: 'var(--text-ui)', color: 'var(--text-muted)', padding: '6px 8px' }}>
                No cartridges mounted yet. Create one in Cartridges or mount a file below.
              </div>
            ) : (
              kbMounted.map(renderMountedItem)
            )}
          </div>

          <div className="rack-group">
            <div className="rack-group-head">
              <span>Weight overlays</span>
              <span className="count-muted">{weightMounted.length}</span>
            </div>
            {weightMounted.length === 0 ? (
              <div style={{ fontSize: 'var(--text-ui)', color: 'var(--text-muted)', padding: '6px 8px' }}>
                No weight overlays mounted.
              </div>
            ) : (
              weightMounted.map(renderMountedItem)
            )}
          </div>

          <div className="rack-group">
            <button
              type="button"
              className="rack-group-toggle"
              onClick={() => setDiskOpen((v) => !v)}
              aria-expanded={diskOpen}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                {diskOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <span>On disk</span>
              </span>
              <span className="count-muted">{unmountedDisk.length}</span>
            </button>

            {diskOpen && (
              <div style={{ marginTop: 4 }}>
                {unmountedDisk.length === 0 ? (
                  <div style={{ fontSize: 'var(--text-ui)', color: 'var(--text-muted)', padding: '6px 8px' }}>
                    All overlay files in this folder are already mounted.
                  </div>
                ) : (
                  unmountedDisk.map((item) => {
                    const mountId = defaultIdFromFile(item);
                    return (
                      <div key={item.path} className="rack-item">
                        <div className="rack-item-top">
                          <span className="rack-item-name" title={item.file_name}>
                            {item.file_name}
                          </span>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                            <button
                              type="button"
                              className="icon-btn sm"
                              title="Inspect file"
                              onClick={() => handleInspect(item.path)}
                            >
                              <Info size={14} strokeWidth={1.6} />
                            </button>
                            <button
                              type="button"
                              className="btn sm"
                              disabled={!item.supported || busyId === item.path}
                              onClick={async () => {
                                setBusyId(item.path);
                                try {
                                  await onMount(mountId, item.path);
                                } finally {
                                  setBusyId(null);
                                }
                              }}
                            >
                              <Plus size={13} strokeWidth={1.8} />
                              Mount
                            </button>
                          </div>
                        </div>
                        <div className="rack-item-meta num" style={{ paddingLeft: 0 }}>
                          <span>
                            {kindHumanLabel(item.kind)} · {formatBytes(item.file_bytes)}
                          </span>
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            )}
          </div>
        </div>

        <div className="rack-footer">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 'var(--text-ui)' }}>
            <span style={{ color: 'var(--text-muted)' }}>Server default</span>
            <span
              style={{
                color: defaultOverlays.length ? 'var(--accent-text)' : 'var(--emerald-text)',
                fontWeight: 500,
              }}
            >
              {defaultOverlays.length === 0
                ? 'Stock (opt-in)'
                : `${defaultOverlays.length} pinned`}
            </span>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              type="button"
              className="btn sm"
              style={{ flex: 1 }}
              disabled={busyId === 'default'}
              onClick={async () => {
                setBusyId('default');
                try {
                  await onApplyDefault(activeBindings);
                } finally {
                  setBusyId(null);
                }
              }}
              title="Set selected overlays as NInfer default for external API clients"
            >
              <Check size={13} strokeWidth={1.8} />
              Pin active
            </button>
            <button
              type="button"
              className="btn sm ghost"
              disabled={busyId === 'default' || defaultOverlays.length === 0}
              onClick={async () => {
                setBusyId('default');
                try {
                  await onApplyDefault([]);
                } finally {
                  setBusyId(null);
                }
              }}
              title="Reset server default back to pure Stock"
            >
              <RotateCcw size={13} strokeWidth={1.6} />
              Reset
            </button>
          </div>
        </div>
      </aside>

      {(inspected || inspectLoading) && (
        <div
          className="modal-backdrop"
          onClick={() => {
            setInspected(null);
            setInspectLoading(false);
          }}
        >
          <div
            className="inspector-drawer"
            onClick={(e) => e.stopPropagation()}
            role="dialog"
            aria-label="Overlay details"
          >
            <div className="inspector-head">
              <div style={{ minWidth: 0 }}>
                <h2 className="view-heading" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
                  {inspected?.metadata?.name ?? 'Loading overlay…'}
                </h2>
                {inspected?.metadata?.kind && (
                  <div style={{ fontSize: 'var(--text-ui)', color: 'var(--text-muted)' }}>
                    {kindHumanLabel(inspected.metadata.kind)}
                  </div>
                )}
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                {inspected?.kb_manifest && onLoadIntoStudio && (
                  <button
                    type="button"
                    className="btn sm primary"
                    onClick={() => {
                      onLoadIntoStudio(inspected.path, inspected);
                      setInspected(null);
                    }}
                  >
                    Edit in Cartridges
                  </button>
                )}
                <button
                  type="button"
                  className="icon-btn sm"
                  onClick={() => setInspected(null)}
                  aria-label="Close inspector"
                >
                  <X size={15} />
                </button>
              </div>
            </div>

            <div className="inspector-body">
              {inspectLoading ? (
                <div style={{ color: 'var(--text-muted)', fontSize: 'var(--text-body)' }}>
                  Reading overlay metadata…
                </div>
              ) : inspected ? (
                <>
                  <div className="kv-grid">
                    <span className="kv-key">File path</span>
                    <span className="kv-val">{inspected.path}</span>
                    <span className="kv-key">Size</span>
                    <span className="kv-val">{formatBytes(inspected.file_bytes)}</span>
                    {inspected.sha256 && (
                      <>
                        <span className="kv-key">SHA-256</span>
                        <span className="kv-val">{inspected.sha256}</span>
                      </>
                    )}
                    {inspected.metadata?.architecture && (
                      <>
                        <span className="kv-key">Architecture</span>
                        <span className="kv-val">{inspected.metadata.architecture}</span>
                      </>
                    )}
                  </div>

                  {inspected.kb_options && (
                    <div style={{ marginBottom: 20 }}>
                      <h3 className="section-heading">Retrieval settings</h3>
                      <div className="code-block">{JSON.stringify(inspected.kb_options, null, 2)}</div>
                    </div>
                  )}

                  {inspected.kb_manifest && (
                    <div>
                      <h3 className="section-heading">
                        <span>Indexed chunks ({inspected.kb_manifest.chunks.length})</span>
                        <span className="count-muted">
                          {Object.keys(inspected.kb_manifest.idf ?? {}).length} terms
                        </span>
                      </h3>
                      {inspected.kb_manifest.chunks.map((ch) => (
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
                          <div className="code-block">{ch.text}</div>
                        </div>
                      ))}
                    </div>
                  )}

                  {!inspected.kb_manifest && inspected.tensors && (
                    <div>
                      <h3 className="section-heading">
                        <span>Tensors ({Object.keys(inspected.tensors).length})</span>
                      </h3>
                      <div className="code-block">
                        {Object.entries(inspected.tensors)
                          .slice(0, 60)
                          .map(([k, v]) => `${k}  [${v.shape.join('×')}]  ${v.dtype}`)
                          .join('\n')}
                      </div>
                    </div>
                  )}
                </>
              ) : null}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
