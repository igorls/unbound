import { useState } from 'react';
import {
  Check,
  Copy,
  Database,
  FlaskConical,
  MessageSquare,
  Moon,
  PanelLeft,
  RefreshCw,
  Sun,
  X,
} from 'lucide-react';
import type { StudioStatus, WorkspaceTab } from '../types';

interface TopBarProps {
  status: StudioStatus | null;
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  composedModel: string;
  activeOverlayCount: number;
  theme: 'dark' | 'light';
  onToggleTheme: () => void;
  onRefresh: () => void;
  onSaveConfig: (ninferUrl: string, overlayDir: string) => Promise<void>;
  onToggleRack: () => void;
}

export function TopBar({
  status,
  activeTab,
  onTabChange,
  composedModel,
  activeOverlayCount,
  theme,
  onToggleTheme,
  onRefresh,
  onSaveConfig,
  onToggleRack,
}: TopBarProps) {
  const [copied, setCopied] = useState(false);
  const [cfgOpen, setCfgOpen] = useState(false);
  const [urlDraft, setUrlDraft] = useState('');
  const [dirDraft, setDirDraft] = useState('');
  const [saving, setSaving] = useState(false);

  const openConfig = () => {
    setUrlDraft(status?.ninfer_url ?? 'http://127.0.0.1:8010');
    setDirDraft(status?.overlay_dir ?? './overlays');
    setCfgOpen((v) => !v);
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(composedModel);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSaveConfig(urlDraft, dirDraft);
      setCfgOpen(false);
    } finally {
      setSaving(false);
    }
  };

  const online = Boolean(status?.online);
  const modelLabel = status?.admin?.model_id ?? 'NInfer';

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="icon-btn mobile-rack-btn"
          onClick={onToggleRack}
          title="Toggle overlays"
          aria-label="Toggle overlays"
        >
          <PanelLeft size={16} strokeWidth={1.6} />
        </button>

        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
              <path
                d="M6 6v8a6 6 0 0 0 12 0V6"
                stroke="currentColor"
                strokeWidth="2.4"
                strokeLinecap="round"
              />
              <circle cx="12" cy="8.5" r="2" fill="var(--emerald)" />
            </svg>
          </span>
          <span>Unbound Studio</span>
        </div>

        <button
          type="button"
          className="engine-btn"
          onClick={openConfig}
          title="Configure NInfer server URL and overlay directory"
        >
          <span className={`dot ${online ? 'online' : 'offline'}`} />
          <span>{online ? modelLabel : 'Engine offline'}</span>
        </button>
      </div>

      <nav className="nav-tabs" aria-label="Workspace">
        <button
          type="button"
          className={`nav-tab ${activeTab === 'playground' ? 'active' : ''}`}
          onClick={() => onTabChange('playground')}
        >
          <MessageSquare size={15} strokeWidth={1.6} />
          <span>Playground</span>
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === 'studio' ? 'active' : ''}`}
          onClick={() => onTabChange('studio')}
        >
          <Database size={15} strokeWidth={1.6} />
          <span>Cartridges</span>
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === 'stress' ? 'active' : ''}`}
          onClick={() => onTabChange('stress')}
        >
          <FlaskConical size={15} strokeWidth={1.6} />
          <span>Stress Lab</span>
        </button>
      </nav>

      <div className="topbar-right">
        <button
          type="button"
          className={`alias-copy-btn ${activeOverlayCount > 0 ? 'active' : ''}`}
          onClick={handleCopy}
          title={`Copy OpenAI model alias: ${composedModel}`}
        >
          <span className="alias-copy-text">
            {copied
              ? 'Copied model alias'
              : activeOverlayCount > 0
                ? `${activeOverlayCount} overlay${activeOverlayCount === 1 ? '' : 's'} active`
                : 'Stock model'}
          </span>
          {copied ? <Check size={14} strokeWidth={1.8} /> : <Copy size={14} strokeWidth={1.6} />}
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={onRefresh}
          title="Refresh engine status"
          aria-label="Refresh status"
        >
          <RefreshCw size={15} strokeWidth={1.6} />
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTheme}
          title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
          aria-label="Toggle color theme"
        >
          {theme === 'dark' ? <Sun size={15} strokeWidth={1.6} /> : <Moon size={15} strokeWidth={1.6} />}
        </button>
      </div>

      {cfgOpen && (
        <div className="popover" role="dialog" aria-label="Engine configuration">
          <div className="popover-head">
            <h2 className="popover-title">Engine connection</h2>
            <button
              type="button"
              className="icon-btn sm"
              onClick={() => setCfgOpen(false)}
              aria-label="Close settings"
            >
              <X size={14} />
            </button>
          </div>
          <div className="field">
            <label htmlFor="cfg-url">NInfer server URL</label>
            <input
              id="cfg-url"
              className="input mono"
              value={urlDraft}
              onChange={(e) => setUrlDraft(e.target.value)}
              placeholder="http://127.0.0.1:8010"
            />
          </div>
          <div className="field">
            <label htmlFor="cfg-dir">Overlay directory</label>
            <input
              id="cfg-dir"
              className="input mono"
              value={dirDraft}
              onChange={(e) => setDirDraft(e.target.value)}
              placeholder="./overlays"
            />
          </div>
          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 14 }}>
            <button type="button" className="btn sm" onClick={() => setCfgOpen(false)}>
              Cancel
            </button>
            <button type="button" className="btn sm primary" disabled={saving} onClick={handleSave}>
              {saving ? 'Saving…' : 'Save changes'}
            </button>
          </div>
        </div>
      )}
    </header>
  );
}
