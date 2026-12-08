import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  fetchDiskOverlays,
  fetchStatus,
  formatBytes,
  mountOverlay,
  setDefaultOverlays,
  unmountOverlay,
  updateConfig,
} from './api';
import { CartridgeStudioView } from './components/CartridgeStudioView';
import { OverlayRack } from './components/OverlayRack';
import { PlaygroundView } from './components/PlaygroundView';
import { StressLabView } from './components/StressLabView';
import { TopBar } from './components/TopBar';
import type {
  ActiveBinding,
  CompileKbConfig,
  DiskOverlayItem,
  InlineDoc,
  InspectOverlayResponse,
  KbCompileResponse,
  StudioStatus,
  WorkspaceTab,
} from './types';

const DEFAULT_STUDIO_DOC: InlineDoc = {
  id: 'doc-1',
  name: 'domain_brief.md',
  content: `# VexorDB 4.2 Engine Notes

VexorDB is a zero-copy hybrid vector and time-series engine built by Kestrel Systems.

- Default wire port: **9184** (TLS gRPC on 9185)
- Write-ahead log codec: **WAL-Z4**
- Snapshot verification digest: **BLAKE3-256**

## Operations & Contacts

- Primary on-call architect: **Dr. Maren Lindholm**
- Recommended memory ceiling per shard: **24 GB**
`,
};

const DEFAULT_KB_CONFIG: CompileKbConfig = {
  max_chunk_chars: 1400,
  chunk_overlap_chars: 150,
  options: {
    top_k: 3,
    max_inject_chars: 4000,
    min_score: 2.0,
    min_term_hits: 2,
    always_inject_if_chars_le: 0,
  },
};

export function App() {
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    const saved = localStorage.getItem('unbound_studio_theme');
    return saved === 'light' ? 'light' : 'dark';
  });
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('playground');
  const [rackOpen, setRackOpen] = useState(false);

  const [status, setStatus] = useState<StudioStatus | null>(null);
  const [diskFiles, setDiskFiles] = useState<DiskOverlayItem[]>([]);
  const [activeBindings, setActiveBindings] = useState<ActiveBinding[]>([]);
  const [initializedSelection, setInitializedSelection] = useState(false);

  // Shared Cartridge Studio draft state (persists across tab switches)
  const [draftName, setDraftName] = useState('vexordb_custom');
  const [docs, setDocs] = useState<InlineDoc[]>([DEFAULT_STUDIO_DOC]);
  const [kbConfig, setKbConfig] = useState<CompileKbConfig>(DEFAULT_KB_CONFIG);

  const [toast, setToast] = useState<{ msg: string; err?: boolean } | null>(null);

  const notify = useCallback((msg: string, err = false) => {
    setToast({ msg, err });
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 4000);
    return () => clearTimeout(t);
  }, [toast]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('unbound_studio_theme', theme);
  }, [theme]);

  const refresh = useCallback(async () => {
    try {
      const [st, disk] = await Promise.all([fetchStatus(), fetchDiskOverlays()]);
      setStatus(st);
      setDiskFiles(disk.files ?? []);

      const mountedIds = new Set((st.admin?.overlays ?? []).map((o) => o.id));
      setActiveBindings((prev) => prev.filter((b) => mountedIds.has(b.id)));

      if (!initializedSelection && (st.admin?.overlays?.length ?? 0) > 0) {
        const kbDefaults = (st.admin?.overlays ?? [])
          .filter((o) => o.kind === 'kb_cartridge_v1')
          .slice(0, 3)
          .map((o) => ({ id: o.id, scale: o.default_scale ?? 1.0 }));
        if (kbDefaults.length > 0) {
          setActiveBindings(kbDefaults);
        }
        setInitializedSelection(true);
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Failed contacting studio backend', true);
    }
  }, [initializedSelection, notify]);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 8000);
    return () => clearInterval(timer);
  }, [refresh]);

  const baseModel = useMemo(() => {
    if (status?.admin?.model_id) return status.admin.model_id;
    const first = status?.models?.find((m) => !m.id.includes(':') && m.id !== 'ninfer-choice-rerank-v1');
    return first?.id ?? 'Qwen4-35B-A3B';
  }, [status]);

  const composedModel = useMemo(() => {
    if (activeBindings.length === 0) return baseModel;
    const parts = activeBindings.map((b) =>
      Math.abs(b.scale - 1.0) < 0.005 ? b.id : `${b.id}@${b.scale.toFixed(2)}`,
    );
    return `${baseModel}:${parts.join('+')}`;
  }, [baseModel, activeBindings]);

  const toggleBinding = (id: string) => {
    setActiveBindings((prev) => {
      if (prev.some((b) => b.id === id)) {
        return prev.filter((b) => b.id !== id);
      }
      const ov = status?.admin?.overlays?.find((o) => o.id === id);
      return [...prev, { id, scale: ov?.default_scale ?? 1.0 }];
    });
  };

  const changeScale = (id: string, scale: number) => {
    setActiveBindings((prev) =>
      prev.map((b) => (b.id === id ? { ...b, scale } : b)),
    );
  };

  const handleMount = async (id: string, path: string) => {
    try {
      await mountOverlay(id, path, true);
      await refresh();
      setActiveBindings((prev) =>
        prev.some((b) => b.id === id) ? prev : [...prev, { id, scale: 1.0 }],
      );
      notify(`Mounted overlay "${id}"`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleUnmount = async (id: string) => {
    try {
      await unmountOverlay(id);
      setActiveBindings((prev) => prev.filter((b) => b.id !== id));
      await refresh();
      notify(`Unmounted "${id}"`);
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleApplyDefault = async (bindings: ActiveBinding[]) => {
    try {
      await setDefaultOverlays(bindings);
      await refresh();
      notify(
        bindings.length === 0
          ? 'Server default reset to pure Stock (opt-in)'
          : `Server default updated to ${bindings.map((b) => b.id).join('+')}`,
      );
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleSaveConfig = async (ninferUrl: string, overlayDir: string) => {
    try {
      await updateConfig({ ninfer_url: ninferUrl, overlay_dir: overlayDir });
      await refresh();
      notify('Updated NInfer engine & overlay directory');
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err), true);
    }
  };

  const handleCompiledAndMounted = async (mountId: string, resp: KbCompileResponse) => {
    await refresh();
    setActiveBindings((prev) =>
      prev.some((b) => b.id === mountId) ? prev : [...prev, { id: mountId, scale: 1.0 }],
    );
    notify(
      `Compiled & mounted "${mountId}" (${resp.num_chunks} chunks, ${formatBytes(resp.overlay_report.file_bytes)})`,
    );
  };

  const handleLoadIntoStudio = (_path: string, inspect: InspectOverlayResponse) => {
    if (!inspect.kb_manifest) return;
    const name = inspect.metadata?.name ?? 'loaded_kb';
    const bySource = new Map<string, string[]>();
    for (const ch of inspect.kb_manifest.chunks) {
      const arr = bySource.get(ch.source) ?? [];
      arr.push(`## ${ch.title}\n\n${ch.text}`);
      bySource.set(ch.source, arr);
    }
    const loadedDocs: InlineDoc[] = Array.from(bySource.entries()).map(([src, parts], i) => ({
      id: `loaded-${Date.now()}-${i}`,
      name: src,
      content: parts.join('\n\n'),
    }));
    if (loadedDocs.length > 0) {
      setDraftName(name);
      setDocs(loadedDocs);
      if (inspect.kb_options) {
        setKbConfig((prev) => ({ ...prev, options: inspect.kb_options! }));
      }
      setActiveTab('studio');
      notify(`Loaded "${name}" into Cartridge Studio`);
    }
  };

  return (
    <div className="app-shell">
      <TopBar
        status={status}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        composedModel={composedModel}
        activeOverlayCount={activeBindings.length}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        onRefresh={refresh}
        onSaveConfig={handleSaveConfig}
        onToggleRack={() => setRackOpen((v) => !v)}
      />

      <div className="workspace">
        <OverlayRack
          open={rackOpen}
          onClose={() => setRackOpen(false)}
          mounted={status?.admin?.overlays ?? []}
          defaultOverlays={status?.admin?.default_overlays ?? []}
          diskFiles={diskFiles}
          activeBindings={activeBindings}
          onToggleBinding={toggleBinding}
          onChangeScale={changeScale}
          onClearBindings={() => setActiveBindings([])}
          onMount={handleMount}
          onUnmount={handleUnmount}
          onApplyDefault={handleApplyDefault}
          onLoadIntoStudio={handleLoadIntoStudio}
        />

        <div style={{ display: activeTab === 'playground' ? 'contents' : 'none' }}>
          <PlaygroundView
            baseModel={baseModel}
            composedModel={composedModel}
            mounted={status?.admin?.overlays ?? []}
            clientToolsPrompt={status?.client_tools_prompt ?? ''}
            online={Boolean(status?.online)}
          />
        </div>

        <div style={{ display: activeTab === 'studio' ? 'contents' : 'none' }}>
          <CartridgeStudioView
            overlayDir={status?.overlay_dir ?? './overlays'}
            draftName={draftName}
            onDraftNameChange={setDraftName}
            docs={docs}
            onDocsChange={setDocs}
            config={kbConfig}
            onConfigChange={setKbConfig}
            onCompiledAndMounted={handleCompiledAndMounted}
            onNotify={notify}
          />
        </div>

        <div style={{ display: activeTab === 'stress' ? 'contents' : 'none' }}>
          <StressLabView
            baseModel={baseModel}
            composedModel={composedModel}
            mounted={status?.admin?.overlays ?? []}
            online={Boolean(status?.online)}
            onNotify={notify}
          />
        </div>
      </div>

      {toast && (
        <div className={`toast ${toast.err ? 'err' : 'ok'}`} role="status">
          <span>{toast.msg}</span>
        </div>
      )}
    </div>
  );
}
export default App;
